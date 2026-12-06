//! Discord's sound on Windows, from the samples it hands to WASAPI.
//!
//! The hooks go on `IAudioClient`'s `Initialize` and `GetService`, to learn
//! the sample format of each stream Discord opens, and on
//! `IAudioRenderClient`'s `GetBuffer` and `ReleaseBuffer`, to read what it
//! writes. All four are AudioSes.dll's, found through a client of our own.
//! A stream opened before the hooks went in, like a call already running
//! when the theme is applied, is first read in the output's mix format. If
//! its blocks don't read as float it is read as 16-bit stereo, what Discord's
//! voice engine writes.

use std::{
   cell::Cell,
   ffi::c_void,
   sync::{
      OnceLock,
      atomic::{
         AtomicBool,
         AtomicPtr,
         Ordering,
      },
   },
};

use super::{
   Format,
   GUESS_LIMIT,
   Known,
   Sample,
   listening,
   measure,
};

type Obj = *mut c_void;
type GetBufferFn = unsafe extern "system" fn(Obj, u32, *mut *mut u8) -> i32;
type ReleaseBufferFn = unsafe extern "system" fn(Obj, u32, u32) -> i32;
type DefaultFn = unsafe extern "system" fn(Obj, u32, u32, *mut Obj) -> i32;
type ActivateFn = unsafe extern "system" fn(Obj, *const Guid, u32, Obj, *mut Obj) -> i32;
type MixFn = unsafe extern "system" fn(Obj, *mut *mut u8) -> i32;
type InitFn = unsafe extern "system" fn(Obj, u32, u32, i64, i64, *const u8, Obj) -> i32;
type ServiceFn = unsafe extern "system" fn(Obj, *const Guid, *mut Obj) -> i32;

#[repr(C)]
#[derive(PartialEq, Eq)]
struct Guid {
   data1: u32,
   data2: u16,
   data3: u16,
   data4: [u8; 8],
}

static CLSID_DEVICE_ENUMERATOR: Guid = Guid {
   data1: 0xBCDE_0395,
   data2: 0xE52F,
   data3: 0x467C,
   data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
};
static IID_DEVICE_ENUMERATOR: Guid = Guid {
   data1: 0xA956_64D2,
   data2: 0x9614,
   data3: 0x4F35,
   data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
};
static IID_AUDIO_CLIENT: Guid = Guid {
   data1: 0x1CB9_AD4C,
   data2: 0xDBFA,
   data3: 0x4C32,
   data4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
};
static IID_RENDER_CLIENT: Guid = Guid {
   data1: 0xF294_ACFC,
   data2: 0x3146,
   data3: 0x4483,
   data4: [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
};

/// Vtable slots, in the order of `mmdeviceapi.h` and `audioclient.h`.
const RELEASE: usize = 2;
const GET_DEFAULT_ENDPOINT: usize = 4;
const ACTIVATE: usize = 3;
const INITIALIZE: usize = 3;
const GET_MIX_FORMAT: usize = 8;
const GET_SERVICE: usize = 14;
const GET_BUFFER: usize = 3;
const RELEASE_BUFFER: usize = 4;

#[link(name = "ole32")]
unsafe extern "system" {
   fn CoInitializeEx(reserved: *mut c_void, flags: u32) -> i32;
   fn CoUninitialize();
   fn CoCreateInstance(
      class: *const Guid,
      outer: Obj,
      context: u32,
      iid: *const Guid,
      out: *mut Obj,
   ) -> i32;
   fn CoTaskMemFree(memory: *mut c_void);
}

#[link(name = "kernel32")]
unsafe extern "system" {
   fn GetModuleHandleW(name: *const u16) -> *mut c_void;
}

/// The output's mix format, for streams opened before the hooks.
static MIX: OnceLock<Format> = OnceLock::new();
/// What each audio client was initialized with, then each render client
/// `GetService` handed out, or why it can't be read.
static CLIENTS: Known<Result<Format, String>> = Known::new();
static RENDERERS: Known<Result<Format, String>> = Known::new();
static ORIG_INIT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static ORIG_SERVICE: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static ORIG_GET: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static ORIG_RELEASE: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
/// Whether each of the four hooks is in this start, in [`install`]'s order.
static HOOKED: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];

/// Render clients that can hold a buffer at once on one thread, past which
/// the oldest buffer is forgotten.
const HELD: usize = 4;

/// A buffer `GetBuffer` handed out and `ReleaseBuffer` didn't take back
/// yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Pending {
   client: usize,
   at:     usize,
   frames: u32,
}

thread_local! {
   /// The buffers render clients hold on this thread, one for each client
   /// and the oldest first.
   static PENDING: Cell<[Option<Pending>; HELD]> = const { Cell::new([None; HELD]) };
}

/// Notes the buffer `GetBuffer` just handed out, in place of one its render
/// client held before.
fn hold(buffer: Pending) {
   take_held(buffer.client);
   let mut held = PENDING.get();
   // With every slot taken, the oldest is likely one whose client went away
   // without releasing it.
   let free = held.iter().position(Option::is_none).unwrap_or_else(|| {
      held.rotate_left(1);
      HELD - 1
   });
   held[free] = Some(buffer);
   PENDING.set(held);
}

/// Takes back the buffer render client `client` holds on this thread.
fn take_held(client: usize) -> Option<Pending> {
   let mut held = PENDING.get();
   let index = held
      .iter()
      .position(|slot| slot.is_some_and(|buffer| buffer.client == client))?;
   held[index..].rotate_left(1);
   let buffer = held[HELD - 1].take();
   PENDING.set(held);
   buffer
}

/// The format of render client `render`: the one it was opened with, or the
/// mix format for one opened before the hooks, then `true` for a guess.
/// `None` when it can't be read.
fn format_of(render: usize) -> Option<(Format, bool)> {
   RENDERERS
      .read(render, |format| format.as_ref().ok().copied())
      .map_or_else(
         || MIX.get().map(|format| (*format, true)),
         |format| format.map(|format| (format, false)),
      )
}

/// Releases the COM object it holds when dropped.
struct Com(Obj);

impl Drop for Com {
   fn drop(&mut self) {
      if !self.0.is_null() {
         // SAFETY: `self.0` is a COM object this code holds one reference to.
         unsafe { method::<unsafe extern "system" fn(Obj) -> u32>(self.0, RELEASE)(self.0) };
      }
   }
}

/// Reads vtable slot `index` of the COM object `obj` as `F`.
///
/// # Safety
///
/// `obj` is a live COM object whose vtable has `index` and whose method there
/// has the signature `F`.
unsafe fn method<F: Copy>(obj: Obj, index: usize) -> F {
   const { assert!(size_of::<F>() == size_of::<usize>()) };
   // SAFETY: forwarded from the caller.
   unsafe {
      let vtbl = *obj.cast::<*const usize>();
      std::mem::transmute_copy(&*vtbl.add(index))
   }
}

fn check(hr: i32, what: &str) -> Result<(), String> {
   if hr < 0 {
      return Err(format!("{what} failed ({:#010x})", hr.cast_unsigned()));
   }
   Ok(())
}

/// Finds the methods to hook through a client of our own on the default
/// output, notes its mix format and hooks them.
pub fn install() -> Result<(), String> {
   const MULTITHREADED: u32 = 0;
   // SAFETY: a thread of our own, not in COM yet.
   let joined = unsafe { CoInitializeEx(std::ptr::null_mut(), MULTITHREADED) } >= 0;
   let found = find();
   if joined {
      // SAFETY: balances the successful CoInitializeEx above.
      unsafe { CoUninitialize() };
   }
   let (mix, methods) = found?;
   let audioses = "audioses.dll"
      .encode_utf16()
      .chain([0])
      .collect::<Vec<u16>>();
   // SAFETY: NUL-terminated UTF-16 name, looked up without loading.
   let module = unsafe { GetModuleHandleW(audioses.as_ptr()) }.addr();
   let inside = |addr: usize| crate::d3d11::module_at(addr) == Some(module);
   if module == 0 || !methods.into_iter().all(inside) {
      return Err("the audio client's methods aren't AudioSes.dll's".to_owned());
   }
   match mix {
      Ok(format) => {
         let _ = MIX.set(format);
      },
      Err(err) => {
         info!("theme shader: the output mixes {err}, streams already open are left out");
      },
   }
   let [initialize, get_service, get_buffer, release_buffer] = methods;
   // A hook already in when a later one fails stays: taking it out while a
   // Discord thread may be inside isn't safe, and it only passes calls on.
   // The next try only adds the ones missing.
   attach(
      0,
      initialize,
      initialize_detour as InitFn as *const (),
      &ORIG_INIT,
   )?;
   attach(
      1,
      get_service,
      get_service_detour as ServiceFn as *const (),
      &ORIG_SERVICE,
   )?;
   attach(
      2,
      get_buffer,
      get_buffer_detour as GetBufferFn as *const (),
      &ORIG_GET,
   )?;
   attach(
      3,
      release_buffer,
      release_buffer_detour as ReleaseBufferFn as *const (),
      &ORIG_RELEASE,
   )?;
   info!("theme shader: reading Discord's sound");
   Ok(())
}

/// Whether every hook went in, after which [`install`] isn't tried again.
pub fn attached() -> bool {
   HOOKED.iter().all(|hooked| hooked.load(Ordering::Acquire))
}

/// Forgets the hooks of an earlier start, which Sunbird took off. The slots
/// keep their entries for a thread still inside an old detour.
pub fn forget_hooks() {
   for hooked in &HOOKED {
      hooked.store(false, Ordering::Release);
   }
}

fn attach(
   index: usize,
   method: usize,
   detour: *const (),
   orig: &'static AtomicPtr<c_void>,
) -> Result<(), String> {
   // In since an earlier try.
   if HOOKED[index].load(Ordering::Acquire) {
      return Ok(());
   }
   // `method` is AudioSes's method the detour has the signature of, and the
   // detour reads the original from `orig`, which Sunbird fills before the
   // jump goes in.
   crate::hook(method, detour, orig).map_err(|err| format!("hooking the audio client: {err}"))?;
   HOOKED[index].store(true, Ordering::Release);
   Ok(())
}

/// The mix format of the default output, then the audio client's
/// `Initialize` and `GetService` and the render client's `GetBuffer` and
/// `ReleaseBuffer`.
fn find() -> Result<(Result<Format, String>, [usize; 4]), String> {
   const CLSCTX_ALL: u32 = 0x17;
   const RENDER: u32 = 0;
   const CONSOLE: u32 = 0;
   const SHARED: u32 = 0;
   const BUFFER_100NS: i64 = 1_000_000;
   let mut out: Obj = std::ptr::null_mut();
   // SAFETY: each call gets the arguments its documented signature takes,
   // each object comes from the call before and is released by its guard,
   // and the format is read within the size it says and freed once.
   unsafe {
      check(
         CoCreateInstance(
            &raw const CLSID_DEVICE_ENUMERATOR,
            std::ptr::null_mut(),
            CLSCTX_ALL,
            &raw const IID_DEVICE_ENUMERATOR,
            &raw mut out,
         ),
         "creating the device enumerator",
      )?;
      let devices = Com(out);
      let default = method::<DefaultFn>(devices.0, GET_DEFAULT_ENDPOINT);
      check(
         default(devices.0, RENDER, CONSOLE, &raw mut out),
         "finding the sound output",
      )?;
      let device = Com(out);
      let activate = method::<ActivateFn>(device.0, ACTIVATE);
      check(
         activate(
            device.0,
            &raw const IID_AUDIO_CLIENT,
            CLSCTX_ALL,
            std::ptr::null_mut(),
            &raw mut out,
         ),
         "opening the sound output",
      )?;
      let client = Com(out);
      let mut mix: *mut u8 = std::ptr::null_mut();
      check(
         method::<MixFn>(client.0, GET_MIX_FORMAT)(client.0, &raw mut mix),
         "reading the mix format",
      )?;
      let format = parse_format(mix);
      let init = method::<InitFn>(client.0, INITIALIZE)(
         client.0,
         SHARED,
         0,
         BUFFER_100NS,
         0,
         mix,
         std::ptr::null_mut(),
      );
      CoTaskMemFree(mix.cast());
      check(init, "opening a stream")?;
      let service = method::<ServiceFn>(client.0, GET_SERVICE);
      check(
         service(client.0, &raw const IID_RENDER_CLIENT, &raw mut out),
         "getting a render client",
      )?;
      let render = Com(out);
      let client_vtbl = *client.0.cast::<*const usize>();
      let render_vtbl = *render.0.cast::<*const usize>();
      Ok((format, [
         *client_vtbl.add(INITIALIZE),
         *client_vtbl.add(GET_SERVICE),
         *render_vtbl.add(GET_BUFFER),
         *render_vtbl.add(RELEASE_BUFFER),
      ]))
   }
}

/// Reads a `WAVEFORMATEX`, or a `WAVEFORMATEXTENSIBLE` after it.
///
/// # Safety
///
/// `format` is a format WASAPI returned or took, as long as its `cbSize`
/// says.
unsafe fn parse_format(format: *const u8) -> Result<Format, String> {
   const PCM: u16 = 1;
   const IEEE_FLOAT: u16 = 3;
   const EXTENSIBLE: u16 = 0xFFFE;
   // SAFETY: a WAVEFORMATEX is 18 bytes, and an extensible one 40 with its
   // sub-format GUID at 24, whose first word is the format tag.
   let read = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(format.add(at), len) };
   let word = |at: usize| u16::from_le_bytes([read(at, 2)[0], read(at, 2)[1]]);
   let mut tag = word(0);
   if tag == EXTENSIBLE && word(16) >= 22 {
      tag = word(24);
   }
   let channels = word(2);
   let rate = u32::from_le_bytes(read(4, 4).try_into().unwrap_or_default());
   let bits = word(14);
   let sample = match (tag, bits) {
      (IEEE_FLOAT, 32) => Sample::Float,
      (PCM, 16) => Sample::Int16,
      (PCM, 32) => Sample::Int32,
      _ => return Err(format!("{bits}-bit samples (format {tag:#x})")),
   };
   Format::new(sample, usize::from(channels), rate)
}

unsafe extern "system" fn initialize_detour(
   client: Obj,
   mode: u32,
   flags: u32,
   duration: i64,
   period: i64,
   format: *const u8,
   session: Obj,
) -> i32 {
   let entry = ORIG_INIT.load(Ordering::Acquire);
   // SAFETY: Sunbird stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, InitFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   let hr = unsafe { orig(client, mode, flags, duration, period, format, session) };
   if hr >= 0 && !format.is_null() {
      crate::guard((), || {
         // SAFETY: WASAPI just took it as the stream's format.
         CLIENTS.note(client.addr(), unsafe { parse_format(format) });
      });
   }
   hr
}

unsafe extern "system" fn get_service_detour(client: Obj, iid: *const Guid, out: *mut Obj) -> i32 {
   let entry = ORIG_SERVICE.load(Ordering::Acquire);
   // SAFETY: Sunbird stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, ServiceFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   let hr = unsafe { orig(client, iid, out) };
   // SAFETY: the caller passes the interface it wants, and on success WASAPI
   // wrote the service where the caller asked.
   if hr < 0 || iid.is_null() || out.is_null() || unsafe { *iid != IID_RENDER_CLIENT } {
      return hr;
   }
   crate::guard((), || note_render(client, out));
   hr
}

/// Notes the format of the render client `GetService` wrote to `out` for
/// audio client `client`.
fn note_render(client: Obj, out: *mut Obj) {
   // SAFETY: `GetService` succeeded, so WASAPI wrote the service at `out`,
   // which the detour checked isn't null.
   let render = unsafe { *out }.addr();
   let format = match CLIENTS.get(client.addr()) {
      Some(Ok(format)) => Ok(format),
      Some(Err(err)) => {
         info!("theme shader: Discord opened a sound stream of {err}, left out");
         Err(err)
      },
      // Opened before the hooks: left out here, so its format is guessed from
      // the mix and can still turn out to be 16-bit.
      None => {
         RENDERERS.forget(render);
         return;
      },
   };
   RENDERERS.note(render, format);
}

unsafe extern "system" fn get_buffer_detour(client: Obj, frames: u32, data: *mut *mut u8) -> i32 {
   let entry = ORIG_GET.load(Ordering::Acquire);
   // SAFETY: Sunbird stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, GetBufferFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   let hr = unsafe { orig(client, frames, data) };
   // Asked for no frames, WASAPI leaves `*data` as it was.
   if hr >= 0 && frames > 0 && !data.is_null() && listening() {
      // SAFETY: on success WASAPI wrote the buffer's address there.
      let at = unsafe { *data };
      crate::guard((), || {
         hold(Pending {
            client: client.addr(),
            at: at.addr(),
            frames,
         });
      });
   }
   hr
}

unsafe extern "system" fn release_buffer_detour(client: Obj, frames: u32, flags: u32) -> i32 {
   crate::guard((), || {
      if let Some(buffer) = take_held(client.addr()) {
         if frames > buffer.frames {
            // WASAPI turns the count down, so the buffer may still be out for
            // a release that follows.
            hold(buffer);
         } else if listening() {
            block(buffer.client, buffer.at, frames, flags);
         }
      }
   });
   let entry = ORIG_RELEASE.load(Ordering::Acquire);
   // SAFETY: Sunbird stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, ReleaseBufferFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   unsafe { orig(client, frames, flags) }
}

/// Measures the `frames` Discord wrote at `at` for render client `client`,
/// reading a stream opened before the hooks as 16-bit stereo once it
/// doesn't read in the mix format.
fn block(client: usize, at: usize, frames: u32, flags: u32) {
   const SILENT: u32 = 2;
   let (Some((format, guessed)), Ok(frames)) = (format_of(client), usize::try_from(frames)) else {
      return;
   };
   let bad = measure(client, at, frames, flags & SILENT != 0, format);
   if guessed && bad == GUESS_LIMIT {
      info!("theme shader: a sound stream opened before the hooks reads as 16-bit stereo");
      let voices = Format::new(Sample::Int16, 2, format.rate);
      RENDERERS.note(client, voices);
   }
}

#[cfg(test)]
mod tests {
   use super::*;
   use crate::audio::tests::{
      RATE,
      voices,
   };

   /// A WAVEFORMATEX for stereo at 48 kHz.
   fn wave_format(tag: u16, bits: u16) -> [u8; 18] {
      let mut format = [0u8; 18];
      format[0..2].copy_from_slice(&tag.to_le_bytes());
      format[2..4].copy_from_slice(&2u16.to_le_bytes());
      format[4..8].copy_from_slice(&RATE.to_le_bytes());
      format[14..16].copy_from_slice(&bits.to_le_bytes());
      format
   }

   #[test]
   fn formats_are_read_from_their_tags() {
      let read = |tag, bits| {
         let format = wave_format(tag, bits);
         // SAFETY: a whole WAVEFORMATEX with no extra bytes.
         unsafe { parse_format(format.as_ptr()) }.map(|format| format.sample)
      };
      assert_eq!(read(3, 32), Ok(Sample::Float));
      assert_eq!(read(1, 16), Ok(Sample::Int16));
      assert_eq!(read(1, 32), Ok(Sample::Int32));
      assert!(read(1, 24).is_err());
      assert!(
         read(0xFFFE, 32).is_err(),
         "an extensible format without its sub-format"
      );
   }

   #[test]
   fn a_call_running_before_the_hooks_reads_as_16_bit() {
      // The mix format is float stereo, the voices 16-bit stereo. Twice the
      // block is there, as a ring buffer would have, since reading it as
      // float reads twice the bytes.
      let _ = MIX.set(Format::new(Sample::Float, 2, RATE).expect("stereo"));
      let bytes = voices(9600);
      let client = bytes.as_ptr().addr();
      for _ in 0..=GUESS_LIMIT {
         block(client, client, 4800, 0);
      }
      let (format, guessed) = format_of(client).expect("a format");
      assert_eq!(
         (format.sample, format.channels, guessed),
         (Sample::Int16, 2, false)
      );
   }

   #[test]
   fn overlapping_buffers_are_released_each_to_its_client() {
      let buffer = |client| {
         Pending {
            client,
            at: client * 0x1000,
            frames: 480,
         }
      };
      hold(Pending { at: 0, ..buffer(1) });
      // A client's next buffer takes the place of its last.
      hold(buffer(1));
      hold(buffer(2));
      assert_eq!(take_held(1), Some(buffer(1)));
      assert_eq!(take_held(1), None);
      assert_eq!(take_held(2), Some(buffer(2)));
      // Past what a thread holds at once, the oldest buffer is forgotten.
      for client in 1..=HELD + 1 {
         hold(buffer(client));
      }
      assert_eq!(take_held(1), None);
      for client in 2..=HELD + 1 {
         assert_eq!(take_held(client), Some(buffer(client)));
      }
   }
}
