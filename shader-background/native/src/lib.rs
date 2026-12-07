//! Draws a theme's `@shader background { ... }` behind Discord's window, as a
//! Sunbird native library the `shader-background` plugin loads.
//!
//! Windows and Linux draw inside GPUI's render pass. On Apple silicon a
//! Metal layer draws behind GPUI. All three follow the active theme in
//! Sunbird's themes folder.

use std::{
   ffi::c_void,
   panic::AssertUnwindSafe,
   sync::{
      PoisonError,
      RwLock,
   },
};

/// Logs through Sunbird as the plugin, at info level.
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
macro_rules! info {
   ($($arg:tt)*) => {
      $crate::log($crate::Level::Info, &format!($($arg)*))
   };
}

/// Logs through Sunbird as the plugin, at warn level.
macro_rules! warn {
   ($($arg:tt)*) => {
      $crate::log($crate::Level::Warn, &format!($($arg)*))
   };
}

#[cfg(any(windows, target_os = "linux"))] mod audio;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod background;
#[cfg(target_os = "linux")] mod blur;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod clock;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod css;
#[cfg(windows)] mod d3d11;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod events;
#[cfg(target_os = "linux")] mod input;
#[cfg(windows)] mod locate;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))] mod metal;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod params;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod picture;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod shader;
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
mod theme;
#[cfg(target_os = "linux")] mod vulkan;
#[cfg(windows)] mod window;

/// The [`Api`] version this library reads.
const ABI_VERSION: u32 = 1;

/// What `sunbird_native_init` receives, laid out as Sunbird's
/// `phoenix_runtime::native::Api`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Api {
   pub version:      u32,
   pub context:      usize,
   pub log:          unsafe extern "C" fn(context: usize, level: u32, text: *const u8, len: usize),
   pub hook: unsafe extern "C" fn(
      context: usize,
      target: *mut c_void,
      detour: *mut c_void,
      original: *mut *mut c_void,
   ) -> i32,
   pub unhook:       unsafe extern "C" fn(context: usize, target: *mut c_void) -> i32,
   pub query: unsafe extern "C" fn(
      context: usize,
      what: *const u8,
      len: usize,
      reply: Reply,
      slot: *mut c_void,
   ) -> i32,
   pub observe_draw: unsafe extern "C" fn(context: usize, callback: Option<DrawCallback>) -> i32,
   pub redraw:       unsafe extern "C" fn(context: usize),
   pub index:        unsafe extern "C" fn(context: usize) -> *const c_void,
   pub cached: unsafe extern "C" fn(
      context: usize,
      name: *const u8,
      len: usize,
      reply: Reply,
      slot: *mut c_void,
   ) -> i32,
   pub cache: unsafe extern "C" fn(
      context: usize,
      name: *const u8,
      len: usize,
      value: *const u8,
      value_len: usize,
   ) -> i32,
   pub keep_frames:   unsafe extern "C" fn(context: usize, on: i32) -> i32,
   pub present_again: unsafe extern "C" fn(context: usize, pace_with_display: i32),
}

/// What newer Sunbird builds put after [`Api`], read only once
/// `query("backdrop")` says it is there.
#[repr(C)]
struct ApiWithBackdrop {
   api:      Api,
   backdrop: BackdropFn,
}

/// Sunbird's `Api::backdrop`.
type BackdropFn =
   unsafe extern "C" fn(context: usize, drawing: i32, reason: *const u8, len: usize) -> i32;

/// How Sunbird and this library answer: `reply(slot, bytes, len)` copies the
/// bytes.
pub type Reply = unsafe extern "C" fn(slot: *mut c_void, bytes: *const u8, len: usize);

/// What [`Api::observe_draw`] runs: GPUI's renderer, then 1 before a draw and
/// 0 after it.
pub type DrawCallback = unsafe extern "C" fn(renderer: usize, entering: i32);

/// Sunbird's API, kept from the last `sunbird_native_init`. Its functions
/// live in Sunbird, which outlives this library's use.
static API: RwLock<Option<Api>> = RwLock::new(None);

fn api() -> Option<Api> {
   *API.read().unwrap_or_else(PoisonError::into_inner)
}

/// Sunbird's `backdrop`, when this Sunbird has it.
static BACKDROP: RwLock<Option<BackdropFn>> = RwLock::new(None);

/// Tells Sunbird whether this library draws behind Discord's window, or why
/// it stopped, so it shows a shader theme's surfaces opaque while it doesn't.
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn backdrop(drawing: bool, reason: Option<&str>) {
   let (Some(api), Some(backdrop)) = (
      api(),
      *BACKDROP.read().unwrap_or_else(PoisonError::into_inner),
   ) else {
      return;
   };
   let (text, len) = reason.map_or((std::ptr::null(), 0), |reason| {
      (reason.as_ptr(), reason.len())
   });
   // SAFETY: Sunbird reads `len` bytes of `text`, which outlives the call.
   unsafe { backdrop(api.context, i32::from(drawing), text, len) };
}

/// Targets this library hooked through Sunbird and hasn't unhooked.
#[cfg(any(windows, target_os = "linux"))]
static HOOKED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Takes off every hook this library put in, so a later start hooks again
/// instead of being refused as a duplicate. Sunbird builds that unload the
/// library on reload took them off already, and answer -1 here.
#[cfg(any(windows, target_os = "linux"))]
fn unhook_all() {
   let hooked = std::mem::take(&mut *HOOKED.lock().unwrap_or_else(PoisonError::into_inner));
   let Some(api) = api() else {
      return;
   };
   for target in hooked {
      // SAFETY: `target` is one this library hooked under this context; a
      // thread still inside its detour reads the original from a static
      // slot, which stays mapped with the library.
      unsafe { (api.unhook)(api.context, std::ptr::with_exposed_provenance_mut(target)) };
   }
}

#[derive(Clone, Copy)]
enum Level {
   Warn = 1,
   #[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
   Info = 2,
}

fn log(level: Level, text: &str) {
   let Some(api) = api() else {
      #[cfg(test)]
      eprintln!("{text}");
      return;
   };
   // SAFETY: `log` reads `len` bytes of `text`, which outlives the call.
   unsafe { (api.log)(api.context, level as u32, text.as_ptr(), text.len()) };
}

/// Runs `f`, or gives `fallback` when it panics: a panic unwinding into
/// Discord's frames would end Discord.
fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
   std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// The index of Discord's code Sunbird built, as `phoenix_sigs::index::Parts`.
/// Blocks for seconds the first time any library asks.
#[cfg(windows)]
fn index_parts() -> Option<&'static phoenix_sigs::index::Parts> {
   let api = api()?;
   // SAFETY: Sunbird's `index` takes the context it gave.
   let parts = unsafe { (api.index)(api.context) };
   // SAFETY: Sunbird keeps the parts it returns for the life of the process.
   unsafe { parts.cast::<phoenix_sigs::index::Parts>().as_ref() }
}

/// `locate`'s result, saved by Sunbird under `name` for this Discord build and
/// this library: the saved one when there is one, else `locate`'s, saved for
/// the next start, a miss too, so a build it doesn't match isn't searched
/// again.
#[cfg(windows)]
fn cached<T: serde::Serialize + serde::de::DeserializeOwned>(
   name: &str,
   locate: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
   let Some(api) = api() else {
      return locate();
   };
   let mut saved = None::<Vec<u8>>;
   // SAFETY: `name` and `saved` outlive the call, and `take_reply` writes the
   // type `saved` has.
   let known = unsafe {
      (api.cached)(
         api.context,
         name.as_ptr(),
         name.len(),
         take_reply,
         (&raw mut saved).cast(),
      )
   };
   if known == 0
      && let Some(found) = saved.and_then(|bytes| serde_json::from_slice(&bytes).ok())
   {
      return found;
   }
   let found = locate();
   if let Ok(json) = serde_json::to_vec(&found) {
      // SAFETY: `name` and `json` outlive the call.
      let status = unsafe { (api.cache)(api.context, name.as_ptr(), name.len(), json.as_ptr(), json.len()) };
      if status != 0 {
         warn!("Sunbird didn't save {name}");
      }
   }
   found
}

/// Takes a reply from Sunbird into the `Option<Vec<u8>>` at `slot`.
unsafe extern "C" fn take_reply(slot: *mut c_void, bytes: *const u8, len: usize) {
   if slot.is_null() || bytes.is_null() {
      return;
   }
   // SAFETY: `slot` is the `Option<Vec<u8>>` the caller passed, and Sunbird
   // passes `len` readable bytes.
   unsafe {
      *slot.cast::<Option<Vec<u8>>>() = Some(std::slice::from_raw_parts(bytes, len).to_vec());
   }
}

/// What Sunbird's `query` answers for `what`.
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn query(what: &str) -> Option<String> {
   query_any(what)
}

fn query_any(what: &str) -> Option<String> {
   let api = api()?;
   let mut answer = None::<Vec<u8>>;
   // SAFETY: `what` and `answer` outlive the call, and `take_reply` writes
   // the type `answer` has.
   let known = unsafe {
      (api.query)(
         api.context,
         what.as_ptr(),
         what.len(),
         take_reply,
         (&raw mut answer).cast(),
      )
   };
   (known == 0)
      .then_some(answer)
      .flatten()
      .and_then(|bytes| String::from_utf8(bytes).ok())
}

/// Hooks `target` through Sunbird, the original's entry landing in `slot`
/// before the jump goes live.
#[cfg(any(windows, target_os = "linux"))]
fn hook(
   target: usize,
   detour: *const (),
   slot: &'static std::sync::atomic::AtomicPtr<c_void>,
) -> Result<(), String> {
   let api = api().ok_or("Sunbird's API is gone")?;
   if target == 0 || detour.is_null() {
      return Err("nothing to hook".to_owned());
   }
   // SAFETY: the caller vouches that `detour` has `target`'s signature and
   // reads its original from `slot`, a static `AtomicPtr` laid out as the
   // `*mut c_void` Sunbird writes.
   let status = unsafe {
      (api.hook)(
         api.context,
         std::ptr::with_exposed_provenance_mut(target),
         detour.cast_mut().cast(),
         slot.as_ptr(),
      )
   };
   if status == 0 {
      HOOKED
         .lock()
         .unwrap_or_else(PoisonError::into_inner)
         .push(target);
      Ok(())
   } else {
      Err(format!("Sunbird refused to hook {target:#x} (see its log)"))
   }
}

/// Asks every visible window for a frame.
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn redraw() {
   if let Some(api) = api() {
      // SAFETY: no preconditions beyond a live API.
      unsafe { (api.redraw)(api.context) };
   }
}

/// Registers `callback` around GPUI's draws, or stops it with `None`.
#[cfg(any(windows, target_os = "linux"))]
fn observe_draw(callback: Option<DrawCallback>) -> bool {
   api().is_some_and(|api| {
      // SAFETY: `callback`, when given, stays mapped with this library.
      unsafe { (api.observe_draw)(api.context, callback) == 0 }
   })
}

#[cfg(any(windows, target_os = "linux"))]
fn keep_frames(on: bool) -> bool {
   api().is_some_and(|api| {
      // SAFETY: the context belongs to this library.
      unsafe { (api.keep_frames)(api.context, i32::from(on)) == 0 }
   })
}

#[cfg(any(windows, target_os = "linux"))]
fn present_again(pace_with_display: bool) {
   if let Some(api) = api() {
      // SAFETY: the renderer calls this after drawing on the window's render thread.
      unsafe { (api.present_again)(api.context, i32::from(pace_with_display)) };
   }
}

/// Copies this process's memory at `from` into `to`, or says it can't
/// instead of faulting.
#[cfg(windows)]
fn copy_memory(from: usize, to: &mut [u8]) -> bool {
   #[link(name = "kernel32")]
   unsafe extern "system" {
      fn GetCurrentProcess() -> *mut c_void;
      fn ReadProcessMemory(
         process: *mut c_void,
         from: *const c_void,
         to: *mut c_void,
         size: usize,
         read: *mut usize,
      ) -> i32;
   }

   let mut read = 0;
   // SAFETY: `to` is writable for its length, and ReadProcessMemory checks
   // the source range instead of faulting.
   let ok = unsafe {
      ReadProcessMemory(
         GetCurrentProcess(),
         std::ptr::without_provenance(from),
         to.as_mut_ptr().cast(),
         to.len(),
         &raw mut read,
      )
   };
   ok != 0 && read == to.len()
}

/// `len` bytes of this process's memory at `addr`, when they are mapped.
#[cfg(windows)]
fn read_memory(addr: usize, len: usize) -> Option<Vec<u8>> {
   let mut bytes = vec![0; len];
   copy_memory(addr, &mut bytes).then_some(bytes)
}

/// The draw callback Sunbird runs around each GPUI draw.
#[cfg(any(windows, target_os = "linux"))]
unsafe extern "C" fn draw_callback(renderer: usize, entering: i32) {
   guard((), || background::on_draw(renderer, entering != 0));
}

/// Starts the library: keeps `api`, then reads the active theme and draws
/// its background shader. Returns 0 when it started. Called again after
/// [`sunbird_native_unload`] when the plugin loads again.
///
/// # Safety
///
/// `api` is null or points to Sunbird's `Api` for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sunbird_native_init(api: *const Api) -> i32 {
   // SAFETY: Sunbird supplies the versioned table for this call.
   guard(-1, || unsafe { with_api(api, start) })
}

/// Registers the Vulkan layer before Discord creates its instance.
///
/// # Safety
///
/// Sunbird passes its API during early startup, before Discord uses the environment.
#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sunbird_native_early(api: *const Api) -> i32 {
   // SAFETY: Sunbird supplies the versioned table and calls before Vulkan initialization.
   guard(-1, || unsafe {
      with_api(api, || {
         let Some(home) = query("home") else {
            return -1;
         };
         vulkan::register(std::path::Path::new(&home));
         vulkan::enable();
         0
      })
   })
}

unsafe fn with_api(api: *const Api, start: impl FnOnce() -> i32) -> i32 {
   if api.is_null() {
      return -2;
   }
   // SAFETY: every host table begins with the version.
   if unsafe { (*api).version } != ABI_VERSION {
      return -3;
   }
   // SAFETY: a version 1 `Api`, copied since it only lives for this call.
   *API.write().unwrap_or_else(PoisonError::into_inner) = Some(unsafe { *api });
   // Sunbird answers this only when its table goes on with `backdrop`.
   let backdrop = (query_any("backdrop").as_deref() == Some("1"))
      // SAFETY: Sunbird said its table ends in `backdrop`, laid out as here.
      .then(|| unsafe { (*api.cast::<ApiWithBackdrop>()).backdrop });
   *BACKDROP.write().unwrap_or_else(PoisonError::into_inner) = backdrop;
   start()
}

#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn start() -> i32 {
   background::start();
   0
}

#[cfg(not(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
fn start() -> i32 {
   warn!("background shaders are unsupported on this platform");
   -1
}

/// Stops drawing, puts back what drawing changed in Discord, drops the GPU
/// objects and takes its hooks off.
#[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
#[unsafe(no_mangle)]
pub extern "C" fn sunbird_native_unload() {
   guard((), || {
      background::stop();
      #[cfg(any(windows, target_os = "linux"))]
      unhook_all();
   });
}

/// Hands a gateway event to the shader's inputs: `arg` is the event's name, a
/// newline, then its JSON, or `current-user`, a newline and the signed-in
/// user's id. Nothing is answered.
///
/// # Safety
///
/// `arg` is null or points to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sunbird_shader_event(
   arg: *const u8,
   len: usize,
   _reply: Reply,
   _slot: *mut c_void,
) {
   if arg.is_null() {
      return;
   }
   // SAFETY: Sunbird passes `len` readable bytes that outlive the call.
   let bytes = unsafe { std::slice::from_raw_parts(arg, len) };
   #[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
   guard((), || {
      let Ok(text) = std::str::from_utf8(bytes) else {
         return;
      };
      let (name, data) = text.split_once('\n').unwrap_or((text, ""));
      events::record(name, &|| Some(data));
   });
   #[cfg(not(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
   let _ = bytes;
}

/// Takes what the user picked for the active theme's `@param` tags, as JSON
/// `{"theme": file, "values": {name: value}}` (nothing keeps them), and
/// answers the active theme's file and parameters as JSON, which the plugin
/// builds its settings page from.
///
/// # Safety
///
/// `arg` is null or points to `len` readable bytes, and `reply` copies the
/// bytes it is given into `slot`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sunbird_shader_params(
   arg: *const u8,
   len: usize,
   reply: Reply,
   slot: *mut c_void,
) {
   let picked = if arg.is_null() {
      &[][..]
   } else {
      // SAFETY: Sunbird passes `len` readable bytes that outlive the call.
      unsafe { std::slice::from_raw_parts(arg, len) }
   };
   #[cfg(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
   {
      let answer = guard(String::new(), || {
         params::exchange(std::str::from_utf8(picked).unwrap_or_default())
      });
      // SAFETY: `reply` copies `answer`, which outlives the call.
      unsafe { reply(slot, answer.as_ptr(), answer.len()) };
   }
   #[cfg(not(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
   let _ = (picked, reply, slot);
}
