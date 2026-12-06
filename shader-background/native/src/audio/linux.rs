//! Discord's sound on Linux. Its own sounds go through cpal to ALSA's
//! `snd_pcm_writei`, and the voice engine plays through `libpipewire`'s
//! `pw_stream_queue_buffer`, or `libpulse`'s `pa_stream_write` where it
//! doesn't load `libpipewire`. Each library is hooked where it's found, and
//! each block is read on its way out.
//!
//! ALSA and `libpulse` say a stream's format. A `pw_stream` only gives the
//! bytes per frame, so one is read as float first, then as 16-bit if its
//! blocks don't read as float, at the 48 kHz Discord's voices play at.

use std::{
   ffi::{
      CStr,
      c_char,
      c_int,
      c_long,
      c_uint,
      c_ulong,
      c_void,
   },
   ptr::NonNull,
   sync::{
      Mutex,
      OnceLock,
      PoisonError,
      atomic::{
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
   layouts,
   listening,
   measure,
};

type Obj = *mut c_void;
type WriteiFn = unsafe extern "C" fn(Obj, *const c_void, c_ulong) -> c_long;
type PulseWriteFn = unsafe extern "C" fn(Obj, *const c_void, usize, Obj, i64, c_int) -> c_int;
type QueueFn = unsafe extern "C" fn(Obj, Obj) -> c_int;
type DestroyFn = unsafe extern "C" fn(Obj);

/// The rate a `pw_stream` is read at.
const PIPEWIRE_RATE: u32 = 48_000;

/// What reads an ALSA stream's format, from `alsa/pcm.h`.
struct Alsa {
   params_size: unsafe extern "C" fn() -> usize,
   current:     unsafe extern "C" fn(Obj, Obj) -> c_int,
   format:      unsafe extern "C" fn(Obj, *mut c_int) -> c_int,
   channels:    unsafe extern "C" fn(Obj, *mut c_uint) -> c_int,
   rate:        unsafe extern "C" fn(Obj, *mut c_uint, *mut c_int) -> c_int,
}

/// What tells a `pw_stream` that plays sound from the others.
struct PipeWire {
   properties: unsafe extern "C" fn(Obj) -> *const c_void,
   get:        unsafe extern "C" fn(*const c_void, *const c_char) -> *const c_char,
}

static ALSA: OnceLock<Alsa> = OnceLock::new();
/// `pa_stream_get_sample_spec`.
static PULSE_SPEC: OnceLock<unsafe extern "C" fn(Obj) -> *const c_void> = OnceLock::new();
static PIPEWIRE: OnceLock<PipeWire> = OnceLock::new();
/// Registered targets survive partial installs until Sunbird removes them on
/// unload.
static HOOKED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static ORIG_WRITEI: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static ORIG_PULSE_WRITE: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static ORIG_QUEUE: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static ORIG_DESTROY: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
/// The `pw_stream`s seen, with the samples one that plays sound is read as.
static PIPEWIRE_STREAMS: Known<Option<Sample>> = Known::new();

/// Hooks the sound libraries Discord has.
pub fn install() -> Result<(), String> {
   let hooked = [
      ("ALSA", alsa()),
      ("PipeWire", pipewire()),
      ("PulseAudio", pulse()),
   ]
   .into_iter()
   .filter_map(|(name, hooked)| {
      match hooked {
         Ok(()) => Some(name),
         Err(err) => {
            info!("theme shader: {name}'s sound isn't read: {err}");
            None
         },
      }
   })
   .collect::<Vec<_>>();
   if hooked.is_empty() {
      return Err("no sound library to read Discord's sound from".to_owned());
   }
   info!(
      "theme shader: reading Discord's sound through {}",
      hooked.join(", ")
   );
   Ok(())
}

fn open(name: &CStr) -> Result<Obj, String> {
   // SAFETY: a NUL-terminated library name. Discord links or loads each of
   // these itself, so this only finds it or loads it a little earlier.
   let lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
   if lib.is_null() {
      return Err(format!("no {}", name.to_string_lossy()));
   }
   Ok(lib)
}

fn attach(
   lib: Obj,
   name: &CStr,
   detour: *const (),
   orig: &'static AtomicPtr<c_void>,
) -> Result<(), String> {
   // SAFETY: a live handle and a NUL-terminated name.
   let target = NonNull::new(unsafe { libc::dlsym(lib, name.as_ptr()) })
      .ok_or_else(|| format!("no {}", name.to_string_lossy()))?;
   let target = target.as_ptr().addr();
   let mut hooked = HOOKED.lock().unwrap_or_else(PoisonError::into_inner);
   if !hooked.contains(&target) {
      crate::hook(target, detour, orig)
         .map_err(|err| format!("hooking {}: {err}", name.to_string_lossy()))?;
      hooked.push(target);
   }
   drop(hooked);
   Ok(())
}

/// The caller supplies the signature declared for `name` by the sound library.
unsafe fn sym<F: Copy>(lib: Obj, name: &CStr) -> Option<F> {
   const { assert!(size_of::<F>() == size_of::<Obj>()) };
   // SAFETY: the caller provides a live library and a matching function type.
   let ptr = NonNull::new(unsafe { libc::dlsym(lib, name.as_ptr()) })?;
   // SAFETY: POSIX function pointers have the size of a dlsym result.
   Some(unsafe { std::mem::transmute_copy(&ptr) })
}

pub fn forget_hooks() {
   HOOKED
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .clear();
   PIPEWIRE_STREAMS.lock().clear();
}

fn alsa() -> Result<(), String> {
   let lib = open(c"libasound.so.2")?;
   let alsa = alsa_getters(lib).ok_or("libasound has no snd_pcm_hw_params getters")?;
   let _ = ALSA.set(alsa);
   attach(
      lib,
      c"snd_pcm_writei",
      writei_detour as WriteiFn as *const (),
      &ORIG_WRITEI,
   )
}

fn alsa_getters(lib: Obj) -> Option<Alsa> {
   // SAFETY: each symbol is read with its type from `alsa/pcm.h`.
   unsafe {
      Some(Alsa {
         params_size: sym(lib, c"snd_pcm_hw_params_sizeof")?,
         current:     sym(lib, c"snd_pcm_hw_params_current")?,
         format:      sym(lib, c"snd_pcm_hw_params_get_format")?,
         channels:    sym(lib, c"snd_pcm_hw_params_get_channels")?,
         rate:        sym(lib, c"snd_pcm_hw_params_get_rate")?,
      })
   }
}

fn pulse() -> Result<(), String> {
   let lib = open(c"libpulse.so.0")?;
   // SAFETY: read with its type from `pulse/stream.h`.
   let spec = unsafe { sym(lib, c"pa_stream_get_sample_spec") }
      .ok_or("libpulse has no pa_stream_get_sample_spec")?;
   let _ = PULSE_SPEC.set(spec);
   attach(
      lib,
      c"pa_stream_write",
      pulse_write_detour as PulseWriteFn as *const (),
      &ORIG_PULSE_WRITE,
   )
}

/// Hooks the libpipewire Discord's voice engine loads, the one
/// `DISCORD_PIPEWIRE_LIBRARY` names when it's set.
fn pipewire() -> Result<(), String> {
   let name = std::env::var_os("DISCORD_PIPEWIRE_LIBRARY")
      .and_then(|name| std::ffi::CString::new(std::os::unix::ffi::OsStringExt::into_vec(name)).ok())
      .unwrap_or_else(|| c"libpipewire-0.3.so.0".to_owned());
   let lib = open(&name)?;
   // SAFETY: each symbol is read with its type from `pipewire/stream.h` and
   // `pipewire/properties.h`.
   let (properties, get) = unsafe {
      (
         sym(lib, c"pw_stream_get_properties"),
         sym(lib, c"pw_properties_get"),
      )
   };
   let (Some(properties), Some(get)) = (properties, get) else {
      return Err("libpipewire has no pw_stream_get_properties".to_owned());
   };
   let _ = PIPEWIRE.set(PipeWire { properties, get });
   attach(
      lib,
      c"pw_stream_destroy",
      destroy_detour as DestroyFn as *const (),
      &ORIG_DESTROY,
   )?;
   attach(
      lib,
      c"pw_stream_queue_buffer",
      queue_detour as QueueFn as *const (),
      &ORIG_QUEUE,
   )
}

unsafe extern "C" fn writei_detour(pcm: Obj, buffer: *const c_void, frames: c_ulong) -> c_long {
   let entry = ORIG_WRITEI.load(Ordering::Acquire);
   // SAFETY: sunhook stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, WriteiFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   let written = unsafe { orig(pcm, buffer, frames) };
   // What ALSA took of the block is measured, since cpal writes the rest
   // again.
   if let Ok(taken) = usize::try_from(written)
      && taken > 0
      && !buffer.is_null()
      && listening()
      && let Some(format) = alsa_format(pcm)
   {
      measure(pcm.addr(), buffer.addr(), taken, false, format);
   }
   written
}

/// The format ALSA stream `pcm` was set up with.
fn alsa_format(pcm: Obj) -> Option<Format> {
   let alsa = ALSA.get()?;
   // `snd_pcm_hw_params_t` is about 600 bytes and holds `unsigned long`s.
   let mut params = [0u64; 256];
   let (mut format, mut channels, mut rate, mut dir) = (0, 0, 0, 0);
   // SAFETY: `pcm` is the stream ALSA just wrote to, and `params` is as
   // large and aligned as ALSA says a `snd_pcm_hw_params_t` is before it's
   // filled and read.
   unsafe {
      if (alsa.params_size)() > size_of_val(&params) {
         return None;
      }
      let params = params.as_mut_ptr().cast::<c_void>();
      if (alsa.current)(pcm, params) < 0
         || (alsa.format)(params, &raw mut format) < 0
         || (alsa.channels)(params, &raw mut channels) < 0
         || (alsa.rate)(params, &raw mut rate, &raw mut dir) < 0
      {
         return None;
      }
   }
   let sample = layouts::alsa_sample(format)?;
   Format::new(sample, usize::try_from(channels).ok()?, rate).ok()
}

unsafe extern "C" fn pulse_write_detour(
   stream: Obj,
   data: *const c_void,
   bytes: usize,
   free: Obj,
   offset: i64,
   seek: c_int,
) -> c_int {
   if !data.is_null()
      && listening()
      && let Some(format) = pulse_format(stream)
   {
      measure(
         stream.addr(),
         data.addr(),
         bytes / format.frame_bytes(),
         false,
         format,
      );
   }
   let entry = ORIG_PULSE_WRITE.load(Ordering::Acquire);
   // SAFETY: sunhook stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, PulseWriteFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   unsafe { orig(stream, data, bytes, free, offset, seek) }
}

/// The format of `stream`, a `pa_stream`.
fn pulse_format(stream: Obj) -> Option<Format> {
   let spec = PULSE_SPEC.get()?;
   // SAFETY: `stream` is the stream the caller writes to.
   let spec = unsafe { spec(stream) };
   let mut bytes = [0u8; layouts::PULSE_SPEC];
   if spec.is_null() || !super::copy(spec.addr(), &mut bytes) {
      return None;
   }
   layouts::pulse_format(&bytes).ok()
}

unsafe extern "C" fn queue_detour(stream: Obj, buffer: Obj) -> c_int {
   if !stream.is_null() && listening() {
      pipewire_block(stream, buffer.addr());
   }
   let entry = ORIG_QUEUE.load(Ordering::Acquire);
   // SAFETY: sunhook stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, QueueFn>(entry) };
   // SAFETY: forwarding the caller's own arguments.
   unsafe { orig(stream, buffer) }
}

unsafe extern "C" fn destroy_detour(stream: Obj) {
   PIPEWIRE_STREAMS.forget(stream.addr());
   let entry = ORIG_DESTROY.load(Ordering::Acquire);
   // SAFETY: sunhook stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, DestroyFn>(entry) };
   // SAFETY: forwarding the caller's own argument.
   unsafe { orig(stream) }
}

/// Measures the buffer a `pw_stream` queues, when the stream plays
/// sound.
fn pipewire_block(stream: Obj, buffer: usize) {
   let key = stream.addr();
   let sample = PIPEWIRE_STREAMS.get(key).unwrap_or_else(|| {
      let sample = plays_sound(stream).then_some(Sample::Float);
      PIPEWIRE_STREAMS.note(key, sample);
      sample
   });
   let (Some(sample), Some(block)) = (sample, layouts::pipewire_block(buffer)) else {
      return;
   };
   let width = sample.width();
   let channels = if block.stride >= width && block.stride % width == 0 {
      block.stride / width
   } else {
      2
   };
   let Ok(format) = Format::new(sample, channels, PIPEWIRE_RATE) else {
      return;
   };
   let bad = measure(
      key,
      block.at,
      block.len / format.frame_bytes(),
      block.empty,
      format,
   );
   if sample == Sample::Float && bad == GUESS_LIMIT {
      info!("theme shader: a PipeWire stream doesn't read as float, reading it as 16-bit");
      PIPEWIRE_STREAMS.note(key, Some(Sample::Int16));
   }
}

/// Whether `stream`, a `pw_stream`, plays sound, from its `media.class`.
fn plays_sound(stream: Obj) -> bool {
   let Some(pipewire) = PIPEWIRE.get() else {
      return false;
   };
   // SAFETY: `stream` is the stream the caller queues a buffer on, its
   // properties live as long as it, and the key is NUL-terminated.
   let class = unsafe {
      let properties = (pipewire.properties)(stream);
      if properties.is_null() {
         return false;
      }
      (pipewire.get)(properties, c"media.class".as_ptr())
   };
   // SAFETY: PipeWire's property values are NUL-terminated strings.
   !class.is_null() && layouts::plays_sound(unsafe { CStr::from_ptr(class) }.to_bytes())
}
