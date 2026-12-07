//! The GPUI window a renderer draws into, for the mouse, scale and focus a
//! background shader reads, and the blur behind it.

use std::{
   ffi::c_void,
   sync::{
      Mutex,
      OnceLock,
      PoisonError,
      atomic::{
         AtomicBool,
         Ordering,
      },
   },
};

use crate::shader::Uniforms;

#[repr(C)]
#[derive(Default)]
struct Point {
   x: i32,
   y: i32,
}

#[link(name = "user32")]
unsafe extern "system" {
   fn IsWindow(hwnd: isize) -> i32;
   fn GetClassNameW(hwnd: isize, buf: *mut u16, max_count: i32) -> i32;
   fn GetWindowThreadProcessId(hwnd: isize, pid: *mut u32) -> u32;
   fn GetForegroundWindow() -> isize;
   fn GetCursorPos(point: *mut Point) -> i32;
   fn ScreenToClient(hwnd: isize, point: *mut Point) -> i32;
   fn GetDpiForWindow(hwnd: isize) -> u32;
   fn GetWindowLongPtrW(hwnd: isize, index: i32) -> isize;
   fn GetSystemMetrics(index: i32) -> i32;
   fn GetAsyncKeyState(key: i32) -> i16;
}

#[link(name = "kernel32")]
unsafe extern "system" {
   fn GetModuleHandleW(name: *const u16) -> *mut c_void;
   fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

/// `ACCENT_POLICY`, what `SetWindowCompositionAttribute` sets the
/// composition of a window to.
#[repr(C)]
struct AccentPolicy {
   state:     u32,
   flags:     u32,
   gradient:  u32,
   animation: u32,
}

/// `WINDOWCOMPOSITIONATTRIBDATA`.
#[repr(C)]
struct CompositionData {
   attribute: u32,
   data:      *mut c_void,
   size:      usize,
}

type SetCompositionFn = unsafe extern "system" fn(isize, *mut CompositionData) -> i32;

/// Windows blurred behind, so that a theme without blur clears them.
static BLURRED: Mutex<Vec<isize>> = Mutex::new(Vec::new());
/// Whether `BLURRED` may hold any, so frames without blur skip its lock.
static ANY_BLURRED: AtomicBool = AtomicBool::new(false);

/// Bytes of a renderer searched for its window handle.
const RENDERER_SCAN: usize = 0x1000;

/// Renderers and the window found in them (0 when none was).
static WINDOWS: Mutex<Vec<(usize, isize)>> = Mutex::new(Vec::new());

fn ours(hwnd: isize) -> bool {
   let mut pid = 0;
   // SAFETY: Win32 queries take any handle value and fail on stale ones.
   unsafe {
      if hwnd == 0 || IsWindow(hwnd) == 0 {
         return false;
      }
      GetWindowThreadProcessId(hwnd, &raw mut pid);
   }
   pid == std::process::id()
}

fn gpui_window(hwnd: isize) -> bool {
   if !ours(hwnd) {
      return false;
   }
   let mut class = [0u16; 32];
   // SAFETY: `class` holds 32 UTF-16 units.
   let len = unsafe { GetClassNameW(hwnd, class.as_mut_ptr(), 32) };
   class
      .get(..usize::try_from(len).unwrap_or(0))
      .is_some_and(|name| String::from_utf16_lossy(name) == "Zed::Window")
}

/// The `Zed::Window` handle stored in GPUI's renderer, which keeps it for
/// its swap chain. Searched once per renderer, through copies of its memory,
/// and only kept when no other window's handle is there too.
fn window_of(renderer: usize) -> Option<isize> {
   let mut known = WINDOWS.lock().unwrap_or_else(PoisonError::into_inner);
   if let Some(&(_, hwnd)) = known.iter().find(|(r, _)| *r == renderer)
      && (hwnd == 0 || gpui_window(hwnd))
   {
      return (hwnd != 0).then_some(hwnd);
   }
   let mut windows = crate::read_memory(renderer, RENDERER_SCAN)
      .unwrap_or_default()
      .as_chunks::<8>()
      .0
      .iter()
      .map(|word| usize::from_le_bytes(*word))
      .filter(|&word| word != 0 && word < 1 << 32)
      .map(usize::cast_signed)
      .filter(|&hwnd| gpui_window(hwnd))
      .collect::<Vec<_>>();
   windows.sort_unstable();
   windows.dedup();
   let found = match windows.as_slice() {
      [hwnd] => Some(*hwnd),
      _ => None,
   };
   known.retain(|(r, _)| *r != renderer);
   if known.len() >= 16 {
      known.remove(0);
   }
   known.push((renderer, found.unwrap_or(0)));
   drop(known);
   if found.is_none() {
      info!(
         "theme shader: {} window handles in renderer {renderer:#x}, using the focused window",
         windows.len()
      );
   }
   found
}

/// Whether `hwnd` is a popup such as a menu or a tooltip, which GPUI makes a
/// tool window.
fn is_popup(hwnd: isize) -> bool {
   const GWL_EXSTYLE: i32 = -20;
   const WS_EX_TOOLWINDOW: isize = 0x80;
   // SAFETY: Win32 queries take any handle value and fail on stale ones.
   unsafe { GetWindowLongPtrW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW != 0 }
}

/// Whether `renderer` draws a window a background goes behind, rather than
/// a popup.
pub fn takes_background(renderer: usize) -> bool {
   window_of(renderer).is_none_or(|hwnd| !is_popup(hwnd))
}

/// Blurs what shows behind `renderer`'s window where the background shader is
/// transparent, or stops doing so, as `blur` says. Popups are left alone.
pub fn sync_blur(renderer: usize, blur: bool) {
   if !blur && !ANY_BLURRED.load(Ordering::Relaxed) {
      return;
   }
   let Some(hwnd) = window_of(renderer).filter(|&hwnd| !is_popup(hwnd)) else {
      return;
   };
   let mut blurred = BLURRED.lock().unwrap_or_else(PoisonError::into_inner);
   if blurred.contains(&hwnd) == blur {
      return;
   }
   if let Err(err) = set_blur(hwnd, blur) {
      static TOLD: AtomicBool = AtomicBool::new(false);
      if !TOLD.swap(true, Ordering::Relaxed) {
         warn!("theme shader: {err}, no blur behind the window");
      }
      // Left as it was, so the next frame tries again.
      return;
   }
   // SAFETY: Win32 queries take any handle value and fail on stale ones.
   blurred.retain(|&other| other != hwnd && unsafe { IsWindow(other) } != 0);
   if blur {
      blurred.push(hwnd);
   }
   ANY_BLURRED.store(!blurred.is_empty(), Ordering::Relaxed);
}

/// Turns DWM's blur behind `hwnd` on or off, through user32's undocumented
/// `SetWindowCompositionAttribute`, which GPUI uses for its own blurred
/// windows too.
fn set_blur(hwnd: isize, blur: bool) -> Result<(), String> {
   const WCA_ACCENT_POLICY: u32 = 19;
   const ACCENT_DISABLED: u32 = 0;
   const ACCENT_ENABLE_BLURBEHIND: u32 = 3;
   static SET: OnceLock<Option<SetCompositionFn>> = OnceLock::new();
   let set = SET.get_or_init(|| {
      let user32 = "user32.dll".encode_utf16().chain([0]).collect::<Vec<u16>>();
      // SAFETY: NUL-terminated names; user32 is loaded in every GUI process
      // and the export, when present, has this signature.
      unsafe {
         let module = GetModuleHandleW(user32.as_ptr());
         let entry = GetProcAddress(module, c"SetWindowCompositionAttribute".as_ptr().cast());
         (!entry.is_null()).then(|| std::mem::transmute::<*mut c_void, SetCompositionFn>(entry))
      }
   });
   let set = set.ok_or("user32 has no SetWindowCompositionAttribute")?;
   let mut policy = AccentPolicy {
      state:     if blur {
         ACCENT_ENABLE_BLURBEHIND
      } else {
         ACCENT_DISABLED
      },
      flags:     0,
      gradient:  0,
      animation: 0,
   };
   let mut data = CompositionData {
      attribute: WCA_ACCENT_POLICY,
      data:      (&raw mut policy).cast(),
      size:      size_of::<AccentPolicy>(),
   };
   // SAFETY: `data` points at a live policy of the size it gives, and the
   // call fails on a stale handle.
   if unsafe { set(hwnd, &raw mut data) } == 0 {
      return Err(format!("SetWindowCompositionAttribute failed on {hwnd:#x}"));
   }
   Ok(())
}

/// The foreground window when it belongs to Discord.
pub fn focused() -> Option<isize> {
   // SAFETY: no preconditions.
   let hwnd = unsafe { GetForegroundWindow() };
   ours(hwnd).then_some(hwnd)
}

/// This frame's `sunbird` uniforms for a `width` x `height` target.
#[expect(
   clippy::cast_precision_loss,
   reason = "pixel sizes, cursor positions and DPI are far below 2^24"
)]
pub fn uniforms(renderer: usize, width: u32, height: u32, time: f32) -> Uniforms {
   let foreground = focused();
   let window = window_of(renderer).or(foreground);
   let mut uniforms = Uniforms {
      resolution: [width as f32, height as f32],
      mouse: [width as f32 / 2.0, height as f32 / 2.0],
      time,
      scale: 1.0,
      discord: crate::events::signals(),
      date: crate::clock::date(),
      audio: crate::audio::levels(),
      param: crate::params::block(),
      ..Uniforms::default()
   };
   let Some(hwnd) = window else {
      return uniforms;
   };
   let mut cursor = Point::default();
   // SAFETY: `cursor` is writable and `hwnd` was checked as a live window;
   // both calls fail harmlessly if it went away since.
   unsafe {
      if GetCursorPos(&raw mut cursor) != 0 && ScreenToClient(hwnd, &raw mut cursor) != 0 {
         uniforms.mouse = [cursor.x as f32, cursor.y as f32];
      }
      let dpi = GetDpiForWindow(hwnd);
      if dpi > 0 {
         uniforms.scale = dpi as f32 / 96.0;
      }
   }
   let has_focus = foreground == Some(hwnd);
   uniforms.focused = f32::from(u8::from(has_focus));
   uniforms.mouse_down = f32::from(u8::from(has_focus && primary_held()));
   uniforms
}

/// Whether the primary mouse button is down, swapped buttons counted.
fn primary_held() -> bool {
   const SM_SWAPBUTTON: i32 = 23;
   const VK_LBUTTON: i32 = 1;
   const VK_RBUTTON: i32 = 2;
   // SAFETY: no preconditions.
   let swapped = unsafe { GetSystemMetrics(SM_SWAPBUTTON) } != 0;
   // SAFETY: no preconditions.
   unsafe { GetAsyncKeyState(if swapped { VK_RBUTTON } else { VK_LBUTTON }) < 0 }
}

/// Takes the blur off every window it was put behind, for unloading.
pub fn unblur_all() {
   let blurred = std::mem::take(&mut *BLURRED.lock().unwrap_or_else(PoisonError::into_inner));
   ANY_BLURRED.store(false, Ordering::Relaxed);
   for hwnd in blurred {
      // SAFETY: Win32 queries take any handle value and fail on stale ones.
      if unsafe { IsWindow(hwnd) } != 0
         && let Err(err) = set_blur(hwnd, false)
      {
         warn!("theme shader: {err}, the blur stays behind {hwnd:#x}");
      }
   }
}
