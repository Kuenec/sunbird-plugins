//! D3D11 side of theme background shaders: a hook on
//! `ID3D11DeviceContext::ClearRenderTargetView` that, inside GPUI's renderer
//! draw only, draws a fullscreen triangle with the theme's shader right after
//! the clear of the window's target.
//!
//! The hook goes on the methods the vtable of GPUI's context points to, read
//! as renderers draw: d3d11 keeps a copy of the vtable in each context and
//! rewrites it, sometimes with another clear method, so a patched slot
//! doesn't last. Calls from anywhere but a marked GPUI draw go straight to
//! d3d11.

use std::{
   cell::Cell,
   ffi::c_void,
   panic::AssertUnwindSafe,
   sync::{
      Mutex,
      OnceLock,
      PoisonError,
      atomic::{
         AtomicBool,
         AtomicPtr,
         AtomicUsize,
         Ordering,
      },
   },
   time::{
      Duration,
      Instant,
   },
};

use crate::{
   background::{
      DRAWING,
      Job,
      Program,
      cannot_draw,
      fail,
      hung,
      job,
      running,
   },
   locate::DirectxClear,
   picture::Picture,
   shader::{
      Bytecode,
      Uniforms,
      buffer_blank,
      buffer_size,
   },
   window,
};

type Obj = *mut c_void;

/// `ID3D11DeviceContext` vtable slots (`d3d11.h` order).
mod ctx {
   pub const GET_DEVICE: usize = 3;
   pub const PS_SET_SHADER_RESOURCES: usize = 8;
   pub const PS_SET_SHADER: usize = 9;
   pub const VS_SET_SHADER: usize = 11;
   pub const DRAW: usize = 13;
   #[cfg(test)]
   pub const MAP: usize = 14;
   #[cfg(test)]
   pub const UNMAP: usize = 15;
   pub const PS_SET_CONSTANT_BUFFERS: usize = 16;
   pub const IA_SET_INPUT_LAYOUT: usize = 17;
   pub const IA_SET_PRIMITIVE_TOPOLOGY: usize = 24;
   pub const OM_SET_RENDER_TARGETS: usize = 33;
   pub const OM_SET_BLEND_STATE: usize = 35;
   pub const RS_SET_STATE: usize = 43;
   pub const RS_SET_VIEWPORTS: usize = 44;
   pub const UPDATE_SUBRESOURCE: usize = 48;
   pub const CLEAR_RENDER_TARGET_VIEW: usize = 50;
   pub const PS_GET_SHADER_RESOURCES: usize = 73;
   pub const PS_GET_SHADER: usize = 74;
   pub const VS_GET_SHADER: usize = 76;
   pub const PS_GET_CONSTANT_BUFFERS: usize = 77;
   pub const IA_GET_INPUT_LAYOUT: usize = 78;
   pub const IA_GET_PRIMITIVE_TOPOLOGY: usize = 83;
   pub const OM_GET_RENDER_TARGETS: usize = 89;
   pub const OM_GET_BLEND_STATE: usize = 91;
   pub const RS_GET_STATE: usize = 94;
   pub const RS_GET_VIEWPORTS: usize = 95;
}

/// `ID3D11Device` vtable slots.
mod dev {
   pub const CREATE_BUFFER: usize = 3;
   pub const CREATE_TEXTURE2D: usize = 5;
   pub const CREATE_SHADER_RESOURCE_VIEW: usize = 7;
   pub const CREATE_RENDER_TARGET_VIEW: usize = 9;
   pub const CREATE_VERTEX_SHADER: usize = 12;
   pub const CREATE_PIXEL_SHADER: usize = 15;
   pub const CREATE_BLEND_STATE: usize = 20;
   pub const GET_DEVICE_REMOVED_REASON: usize = 39;
}

const ADD_REF: usize = 1;
const RELEASE: usize = 2;
/// `ID3D11View::GetResource`.
const VIEW_GET_RESOURCE: usize = 7;
/// `ID3D11Resource::GetType`.
const RESOURCE_GET_TYPE: usize = 7;
/// `ID3D11Texture2D::GetDesc`.
const TEXTURE2D_GET_DESC: usize = 10;
const RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const TOPOLOGY_TRIANGLELIST: u32 = 4;
/// The pixel shader slot the buffer is read from, `t1` in the HLSL naga
/// writes for binding 1.
const BUFFER_SLOT: u32 = 1;
/// Windows that keep a buffer each; past that the one drawn longest ago
/// goes.
const MAX_BUFFERS: usize = 4;
/// The slot the theme's picture is read from, `t2` for binding 2.
const IMAGE_SLOT: u32 = 2;
/// `DXGI_ERROR_DEVICE_HUNG`: the device was removed over what was sent to it.
const DEVICE_HUNG: i32 = 0x887A_0006_u32.cast_signed();
/// Within this, a second device lost while the same shader draws counts as
/// that shader's doing, whatever Windows says: a shader the GPU can't finish
/// loses every device it draws on, and Windows bug checks after a few GPU
/// resets within a minute.
const LOSS_WINDOW: Duration = Duration::from_secs(60);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Viewport {
   x:         f32,
   y:         f32,
   width:     f32,
   height:    f32,
   min_depth: f32,
   max_depth: f32,
}

#[repr(C)]
struct BufferDesc {
   byte_width:      u32,
   usage:           u32,
   bind_flags:      u32,
   cpu_access:      u32,
   misc_flags:      u32,
   structure_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TargetBlend {
   enable:     i32,
   src:        u32,
   dest:       u32,
   op:         u32,
   src_alpha:  u32,
   dest_alpha: u32,
   op_alpha:   u32,
   write_mask: u8,
}

#[repr(C)]
struct BlendDesc {
   alpha_to_coverage: i32,
   independent:       i32,
   targets:           [TargetBlend; 8],
}

#[repr(C)]
struct SubresourceData {
   data:        *const c_void,
   row_pitch:   u32,
   slice_pitch: u32,
}

#[repr(C)]
#[derive(Default)]
struct Texture2dDesc {
   width:      u32,
   height:     u32,
   mip_levels: u32,
   array_size: u32,
   format:     u32,
   samples:    [u32; 2],
   usage:      u32,
   bind_flags: u32,
   cpu_access: u32,
   misc_flags: u32,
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

/// Releases `obj` when it isn't null.
///
/// # Safety
///
/// `obj` is null or a COM object this code holds one reference to.
unsafe fn release(obj: Obj) {
   if !obj.is_null() {
      // SAFETY: forwarded from the caller.
      unsafe { method::<unsafe extern "system" fn(Obj) -> u32>(obj, RELEASE)(obj) };
   }
}

type ClearFn = unsafe extern "system" fn(Obj, Obj, *const [f32; 4]);

/// How many distinct d3d11 clear methods can be hooked.
const CLEARS: usize = 4;
/// d3d11's clear methods seen in GPUI's context, each hooked into the slot
/// of the same index, or why it couldn't be.
static CLEAR_HOOKS: Mutex<Vec<(usize, Result<(), String>)>> = Mutex::new(Vec::new());
/// The entries that run d3d11's clear methods, filled by sunhook before its
/// jump.
static ORIG_CLEARS: [AtomicPtr<c_void>; CLEARS] =
   [const { AtomicPtr::new(std::ptr::null_mut()) }; CLEARS];
/// The detour hooking each slot.
const CLEAR_DETOURS: [ClearFn; CLEARS] = [
   clear_detour::<0>,
   clear_detour::<1>,
   clear_detour::<2>,
   clear_detour::<3>,
];
/// Armed draws in a row whose clear missed the hook before that is logged.
const MISSED_LIMIT: usize = 120;
static MISSED: AtomicUsize = AtomicUsize::new(0);
static TOLD_MISSED: AtomicBool = AtomicBool::new(false);

/// A GPUI renderer draw waiting for the clear of its target.
#[derive(Clone, Copy)]
struct Armed {
   renderer: usize,
   /// The view the draw clears for its window.
   view:     usize,
   /// The d3d11 context it clears through.
   context:  usize,
}

thread_local! {
   /// The GPUI renderer drawing on this thread, until it clears its target.
   static FRAME: Cell<Option<Armed>> = const { Cell::new(None) };
}

#[link(name = "kernel32")]
unsafe extern "system" {
   fn GetModuleHandleW(name: *const u16) -> *mut c_void;
   fn GetModuleHandleExW(flags: u32, name: *const u16, module: *mut *mut c_void) -> i32;
   fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, size: u32) -> u32;
}

/// The file of `module`, or of the executable for `None`.
pub fn module_file(module: Option<usize>) -> Option<std::path::PathBuf> {
   use std::os::windows::ffi::OsStringExt as _;
   let mut name = vec![0u16; 32 * 1024];
   let size = u32::try_from(name.len()).unwrap_or(u32::MAX);
   let module = module.map_or(std::ptr::null_mut(), std::ptr::with_exposed_provenance_mut);
   // SAFETY: `name` holds `size` UTF-16 units; a null module is the
   // executable.
   let len = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), size) } as usize;
   (len > 0 && len < name.len())
      .then(|| std::ffi::OsString::from_wide(&name[..len]).into())
}

/// The word at `addr`, read without trusting that it is mapped.
pub fn read_word(addr: usize) -> Option<usize> {
   let mut bytes = [0; size_of::<usize>()];
   crate::copy_memory(addr, &mut bytes).then(|| usize::from_le_bytes(bytes))
}

/// d3d11.dll, when it is loaded.
fn d3d11_module() -> Option<usize> {
   let name = "d3d11.dll".encode_utf16().chain([0]).collect::<Vec<u16>>();
   // SAFETY: NUL-terminated UTF-16 name, looked up without loading.
   let module = unsafe { GetModuleHandleW(name.as_ptr()) }.addr();
   (module != 0).then_some(module)
}

/// The module `addr` lies in.
pub fn module_at(addr: usize) -> Option<usize> {
   const FROM_ADDRESS: u32 = 4;
   const UNCHANGED_REFCOUNT: u32 = 2;
   let mut module = std::ptr::null_mut();
   // SAFETY: with FROM_ADDRESS the name is only an address to look up, and
   // the module's reference count stays as it is.
   let found = unsafe {
      GetModuleHandleExW(
         FROM_ADDRESS | UNCHANGED_REFCOUNT,
         std::ptr::without_provenance(addr),
         &raw mut module,
      )
   };
   (found != 0 && !module.is_null()).then(|| module.addr())
}

/// Hooks d3d11's `ClearRenderTargetView` at `method` into slot `index`.
/// The hook goes on the method rather than the vtable because d3d11 keeps a
/// copy of the vtable in each context and rewrites it while drawing.
fn attach(method: usize, index: usize) -> Result<(), String> {
   if d3d11_module().is_none() || module_at(method) != d3d11_module() {
      return Err(format!(
         "the context clears through {method:#x}, outside d3d11.dll"
      ));
   }
   // `method` is d3d11's `ClearRenderTargetView`, whose signature the detour
   // has, and the detour reads the original from the slot Sunbird fills
   // before the jump.
   crate::hook(
      method,
      CLEAR_DETOURS[index] as *const (),
      &ORIG_CLEARS[index],
   )
   .map_err(|err| format!("hooking ClearRenderTargetView: {err}"))?;
   info!("theme shader: hooked d3d11's ClearRenderTargetView @ {method:#x}");
   Ok(())
}

/// Forgets the clear hooks of an earlier start, which are off by now. The
/// slots keep their entries for a thread still inside an old detour.
pub fn forget_hooks() {
   CLEAR_HOOKS
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .clear();
   MISSED.store(0, Ordering::Relaxed);
   TOLD_MISSED.store(false, Ordering::Relaxed);
}

/// Waits for draws inside a hooked clear to finish, then releases the GPU
/// objects. [`running`] is false by then, so no new draw starts.
pub fn release_after_draws() {
   // A draw takes a frame at most; past a second something is stuck, and
   // its objects are better leaked than released under it.
   for _ in 0..1000 {
      if DRAWING.load(Ordering::SeqCst) == 0 {
         drop_pipeline();
         return;
      }
      std::thread::sleep(Duration::from_millis(1));
   }
   warn!("theme shader: a draw didn't finish, its GPU objects stay");
}

/// Hooks the clear method `context` calls, the first time it shows up.
/// False when that method couldn't be hooked.
fn hook(context: usize) -> bool {
   let Some((vtable, method)) = clear_method(context) else {
      // A live context always reads, so the located offset is wrong here.
      cannot_draw("Sunbird can't read how Discord clears its window.");
      return false;
   };
   let (ok, new) = hook_method(method);
   if ok && new {
      hook_drawing_clear(vtable);
   }
   ok
}

/// `context`'s vtable and the clear method in it.
fn clear_method(context: usize) -> Option<(usize, usize)> {
   let vtable = read_word(context)?;
   let slot = ctx::CLEAR_RENDER_TARGET_VIEW * size_of::<usize>();
   Some((vtable, read_word(vtable.checked_add(slot)?)?))
}

/// Hooks the clear of the d3d11 vtable template closest to the context's
/// `vtable`. d3d11 rebuilds the context's vtable from these templates as its
/// state changes, and GPUI's clear can run through another method than the
/// one in place when its draw starts (seen with d3d11 10.0.28120, where GPUI
/// never called the first). Which template is closest depends on when the
/// vtable is read, so a missed clear tries again.
fn hook_drawing_clear(vtable: usize) {
   const SLOTS: usize = 144;
   let Some((module, words)) = D3D11_IMAGE.get_or_init(d3d11_image) else {
      return;
   };
   let live = (0..SLOTS)
      .map(|slot| read_word(vtable + slot * size_of::<usize>()).unwrap_or(0))
      .collect::<Vec<_>>();
   if let Some(other) = closest_clear(words, &live)
      .filter(|&clear| module_at(clear) == Some(*module))
   {
      hook_method(other);
   }
}

/// d3d11.dll's base and its image as words, which hold its vtable templates.
static D3D11_IMAGE: OnceLock<Option<(usize, Vec<usize>)>> = OnceLock::new();

fn d3d11_image() -> Option<(usize, Vec<usize>)> {
   const PAGE: usize = 0x1000;
   let module = d3d11_module()?;
   let header = module + read_u32(module + 0x3c)? as usize;
   let size = read_u32(header + 0x50)? as usize;
   let mut image = vec![0u8; size];
   // Unreadable pages stay zero.
   for (at, page) in image.chunks_mut(PAGE).enumerate() {
      crate::copy_memory(module + at * PAGE, page);
   }
   let words = image
      .as_chunks::<{ size_of::<usize>() }>()
      .0
      .iter()
      .map(|word| usize::from_le_bytes(*word))
      .collect();
   Some((module, words))
}

fn read_u32(addr: usize) -> Option<u32> {
   let mut bytes = [0; 4];
   crate::copy_memory(addr, &mut bytes).then(|| u32::from_le_bytes(bytes))
}

/// The clear slot of the table in `words` that shares the most entries with
/// `live`, starting with its first, when it shares at least half.
fn closest_clear(words: &[usize], live: &[usize]) -> Option<usize> {
   let first = *live.first()?;
   words
      .windows(live.len())
      .filter(|table| table[0] == first)
      .map(|table| (table.iter().zip(live).filter(|(a, b)| a == b).count(), table))
      .max_by_key(|(same, _)| *same)
      .filter(|(same, _)| *same * 2 >= live.len())
      .and_then(|(_, table)| table.get(ctx::CLEAR_RENDER_TARGET_VIEW).copied())
}

/// Hooks `method` unless it was seen before. Returns whether it is hooked,
/// and whether it was new.
fn hook_method(method: usize) -> (bool, bool) {
   let mut hooks = CLEAR_HOOKS.lock().unwrap_or_else(PoisonError::into_inner);
   if let Some((_, hooked)) = hooks.iter().find(|(seen, _)| *seen == method) {
      return (hooked.is_ok(), false);
   }
   let hooked = if hooks.len() < CLEARS {
      attach(method, hooks.len())
   } else {
      Err(format!(
         "GPUI's context clears through a {}th method, {method:#x}",
         CLEARS + 1
      ))
   };
   if let Err(err) = &hooked {
      warn!("theme shader: {err}, no background drawn through it");
   }
   let ok = hooked.is_ok();
   hooks.push((method, hooked));
   drop(hooks);
   if !ok {
      cannot_draw("Sunbird can't hook how Discord clears its window.");
   }
   (ok, true)
}

/// Marks a draw of `renderer` on this thread, hooking d3d11's clear when it
/// is new. Returns false when it draws a popup or there is nothing to hook.
/// A damage rectangle left from before damage tracking was turned off would
/// have GPUI redraw only that rectangle and leave the rest of an animated
/// background behind, so an armed draw drops it and redraws everything.
///
/// `renderer` is the `DirectXRenderer` Sunbird says is about to draw on this
/// thread.
pub fn arm(renderer: usize, clear: &DirectxClear) -> bool {
   if !window::takes_background(renderer) {
      return false;
   }
   let word = |offset: usize| {
      renderer
         .checked_add(offset)
         .and_then(read_word)
         .filter(|&word| word != 0)
   };
   let (Some(view), Some(context)) = (word(clear.target), word(clear.context)) else {
      return false;
   };
   let Some(tag) = renderer
      .checked_add(clear.damage)
      .filter(|tag| tag.is_multiple_of(align_of::<u32>()) && crate::copy_memory(*tag, &mut [0; 4]))
   else {
      return false;
   };
   if !hook(context) {
      return false;
   }
   FRAME.set(Some(Armed {
      renderer,
      view,
      context,
   }));
   // SAFETY: the tag is an aligned `u32` of the renderer this thread has
   // exclusive use of during its draw, read just above, at the offset the
   // locator read from `draw`'s own test; 0 is `None`.
   unsafe { std::ptr::with_exposed_provenance_mut::<u32>(tag).write(0) };
   true
}

/// Ends the draw [`arm`] marked. When no clear went through the hooks, hooks
/// what the context clears through now, and past [`MISSED_LIMIT`] gives up.
pub fn disarm() {
   let Some(missed) = FRAME.take() else {
      return;
   };
   let count = MISSED.fetch_add(1, Ordering::Relaxed);
   if count < MISSED_LIMIT
      && let Some((vtable, method)) = clear_method(missed.context)
   {
      hook_method(method);
      hook_drawing_clear(vtable);
   }
   if count == MISSED_LIMIT && !TOLD_MISSED.swap(true, Ordering::Relaxed) {
      warn!("theme shader: GPUI's draws stopped clearing through the hook, no background drawn");
      cannot_draw("Discord stopped clearing its window through Sunbird's hook.");
   }
}

/// Forgets a draw this thread armed and never ended, which an unload in the
/// middle of a frame leaves.
pub fn forget_frame() {
   FRAME.set(None);
}

/// Releases the shaders of a theme that is gone. Called by renderer draws
/// while no theme has a background shader.
pub fn drop_pipeline() {
   let old = PIPELINE
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .take();
   if let Some(old) = old {
      old.release();
   }
   drop_buffer();
}

fn drop_buffer() {
   let old = std::mem::take(&mut *BUFFERS.lock().unwrap_or_else(PoisonError::into_inner));
   for old in old {
      old.release();
   }
}

/// The hook in slot `N`. It draws the background under the clear of an armed
/// draw's target only: a draw can first clear smaller textures, such as
/// what a hovered element is drawn into.
unsafe extern "system" fn clear_detour<const N: usize>(
   context: Obj,
   view: Obj,
   color: *const [f32; 4],
) {
   let entry = ORIG_CLEARS[N].load(Ordering::Acquire);
   // SAFETY: Sunbird stores the original's entry before the jump goes in.
   let orig = unsafe { std::mem::transmute::<*mut c_void, ClearFn>(entry) };
   // Counted before `running` is read, so `stop` either sees this draw or
   // this draw sees it stopped.
   DRAWING.fetch_add(1, Ordering::SeqCst);
   let cleared = Cell::new(false);
   let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
      // SAFETY: GPUI's own arguments, live for the call.
      unsafe { clear_armed(orig, &cleared, context, view) };
   }));
   DRAWING.fetch_sub(1, Ordering::SeqCst);
   if !cleared.get() {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { orig(context, view, color) };
   }
}

/// The clear hook's work: when `view` is an armed draw's target, clears it
/// opaque with `orig` and draws the background over it. `cleared` says
/// whether it cleared.
///
/// # Safety
///
/// `orig` is d3d11's clear, and `context` and `view` the live objects GPUI
/// clears with, on its render thread.
unsafe fn clear_armed(orig: ClearFn, cleared: &Cell<bool>, context: Obj, view: Obj) {
   let armed = FRAME.get().filter(|armed| armed.view == view.addr());
   let Some(Armed { renderer, .. }) = armed else {
      return;
   };
   FRAME.set(None);
   MISSED.store(0, Ordering::Relaxed);
   let Some(job) = job().filter(|_| running()) else {
      return;
   };
   // An opaque clear in the theme's base color: all that shows when the
   // shader can't draw, and what it replaces when it can.
   cleared.set(true);
   crate::background::owns_clear();
   // SAFETY: forwarded from the caller; `job.fallback` outlives the call.
   unsafe { orig(context, view, &raw const job.fallback) };
   let Program::Ready(bytecode) = &job.program else {
      return;
   };
   let drawn = std::panic::catch_unwind(AssertUnwindSafe(|| {
      // SAFETY: `context` and `view` are the live objects GPUI is clearing
      // with, on its render thread.
      unsafe { draw(context, view, renderer, &job, bytecode) }
   }));
   match drawn {
      Ok(Ok(())) => crate::present_again(false),
      Ok(Err(Stop::Failed(err))) => fail(job.generation, &err),
      Ok(Err(Stop::Hung)) => hung(job.generation),
      Err(_) => fail(job.generation, "drawing panicked"),
   }
}

/// Why a draw stopped.
#[derive(Debug)]
enum Stop {
   /// The shader can't draw: it is logged and the opaque clear stays.
   Failed(String),
   /// The device was lost under the shader, as its own doing.
   Hung,
}

impl From<String> for Stop {
   fn from(err: String) -> Self {
      Self::Failed(err)
   }
}

impl From<&str> for Stop {
   fn from(err: &str) -> Self {
      Self::Failed(err.to_owned())
   }
}

/// Shaders and constant buffer for one device and shader generation. COM
/// objects are kept as addresses with their provenance exposed, which
/// `as Obj` takes back.
struct Pipeline {
   /// Held so a new device can't reuse its address while these live.
   device:     usize,
   generation: u64,
   vertex:     usize,
   pixel:      usize,
   /// The `state` pass's pixel shader, 0 without one.
   state:      usize,
   uniforms:   usize,
   /// Replaces the clear with the shader's color premultiplied by its alpha,
   /// and that alpha: GPUI presents through `DirectComposition` with
   /// premultiplied alpha, so a shader returning less than 1 lets the
   /// desktop show through the window.
   blend:      usize,
   /// The theme's picture and the view shaders read it through, 0 when the
   /// shader reads none.
   picture:    [usize; 2],
}

impl Pipeline {
   fn release(self) {
      // SAFETY: each is null or holds the reference this pipeline took.
      unsafe {
         release(self.picture[1] as Obj);
         release(self.picture[0] as Obj);
         release(self.blend as Obj);
         release(self.uniforms as Obj);
         release(self.state as Obj);
         release(self.pixel as Obj);
         release(self.vertex as Obj);
         release(self.device as Obj);
      }
   }
}

static PIPELINE: Mutex<Option<Pipeline>> = Mutex::new(None);

/// What a `state` pass draws into: two half-float textures, one read while
/// the other is drawn, kept per window until the device, the theme or the
/// window's size changes. Its objects are kept like [`Pipeline`]'s.
struct Buffer {
   /// The renderer of the window it belongs to.
   renderer:   usize,
   /// Held so a new device can't reuse its address while these live.
   device:     usize,
   generation: u64,
   size:       (u32, u32),
   textures:   [usize; 2],
   targets:    [usize; 2],
   views:      [usize; 2],
   /// The texture the next `state` pass draws into.
   next:       usize,
   /// Frames drawn into it so far.
   frame:      u32,
}

impl Buffer {
   fn release(self) {
      // SAFETY: each is null or holds the reference this buffer took.
      unsafe {
         for obj in self
            .views
            .into_iter()
            .chain(self.targets)
            .chain(self.textures)
         {
            release(obj as Obj);
         }
         release(self.device as Obj);
      }
   }
}

/// The buffers of the windows drawn lately, the one drawn last at the end.
static BUFFERS: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());

/// Makes `renderer`'s buffer of `size` on `device`, cleared to zero with `c`.
///
/// # Safety
///
/// `c` is a live context of the live `device`, outside any armed clear.
unsafe fn make_buffer(
   c: Obj,
   device: Obj,
   renderer: usize,
   generation: u64,
   size: (u32, u32),
) -> Result<Buffer, String> {
   type CreateTextureFn =
      unsafe extern "system" fn(Obj, *const Texture2dDesc, *const c_void, *mut Obj) -> i32;
   type CreateViewFn = unsafe extern "system" fn(Obj, Obj, *const c_void, *mut Obj) -> i32;
   const FORMAT_R16G16B16A16_FLOAT: u32 = 10;
   const BIND_SHADER_RESOURCE: u32 = 0x8;
   const BIND_RENDER_TARGET: u32 = 0x20;
   let desc = Texture2dDesc {
      width: size.0,
      height: size.1,
      mip_levels: 1,
      array_size: 1,
      format: FORMAT_R16G16B16A16_FLOAT,
      samples: [1, 0],
      bind_flags: BIND_SHADER_RESOURCE | BIND_RENDER_TARGET,
      ..Texture2dDesc::default()
   };
   // SAFETY: `device` and `c` are live and every out pointer is writable.
   // Each created object's reference moves into `buffer`, which takes one
   // on `device` too.
   unsafe {
      method::<unsafe extern "system" fn(Obj) -> u32>(device, ADD_REF)(device);
      let mut buffer = Buffer {
         renderer,
         device: device.expose_provenance(),
         generation,
         size,
         textures: [0; 2],
         targets: [0; 2],
         views: [0; 2],
         next: 0,
         frame: 0,
      };
      for i in 0..2 {
         let mut out = std::ptr::null_mut();
         let hr = method::<CreateTextureFn>(device, dev::CREATE_TEXTURE2D)(
            device,
            &raw const desc,
            std::ptr::null(),
            &raw mut out,
         );
         buffer.textures[i] = out.expose_provenance();
         if hr < 0 {
            buffer.release();
            return Err(format!("CreateTexture2D failed for the buffer ({hr:#x})"));
         }
         let texture = out;
         out = std::ptr::null_mut();
         let hr = method::<CreateViewFn>(device, dev::CREATE_RENDER_TARGET_VIEW)(
            device,
            texture,
            std::ptr::null(),
            &raw mut out,
         );
         buffer.targets[i] = out.expose_provenance();
         if hr < 0 {
            buffer.release();
            return Err(format!(
               "CreateRenderTargetView failed for the buffer ({hr:#x})"
            ));
         }
         out = std::ptr::null_mut();
         let hr = method::<CreateViewFn>(device, dev::CREATE_SHADER_RESOURCE_VIEW)(
            device,
            texture,
            std::ptr::null(),
            &raw mut out,
         );
         buffer.views[i] = out.expose_provenance();
         if hr < 0 {
            buffer.release();
            return Err(format!(
               "CreateShaderResourceView failed for the buffer ({hr:#x})"
            ));
         }
         // No clear is armed, so the hook passes this one straight on.
         let zero = [0.0_f32; 4];
         method::<ClearFn>(c, ctx::CLEAR_RENDER_TARGET_VIEW)(
            c,
            buffer.targets[i] as Obj,
            &raw const zero,
         );
      }
      Ok(buffer)
   }
}

/// Builds the shaders for `device`, which this takes the reference of.
///
/// # Safety
///
/// `device` is a live `ID3D11Device`.
#[expect(clippy::too_many_lines, reason = "one pipeline, made object by object")]
unsafe fn build(device: Obj, generation: u64, bytecode: &Bytecode) -> Result<Pipeline, String> {
   type CreateShaderFn = unsafe extern "system" fn(Obj, *const u8, usize, Obj, *mut Obj) -> i32;
   type CreateBufferFn =
      unsafe extern "system" fn(Obj, *const BufferDesc, *const c_void, *mut Obj) -> i32;
   const USAGE_DEFAULT: u32 = 0;
   const BIND_CONSTANT_BUFFER: u32 = 4;
   type CreateBlendFn = unsafe extern "system" fn(Obj, *const BlendDesc, *mut Obj) -> i32;
   const BLEND_ZERO: u32 = 1;
   const BLEND_ONE: u32 = 2;
   const BLEND_SRC_ALPHA: u32 = 5;
   const BLEND_OP_ADD: u32 = 1;
   const WRITE_ALL: u8 = 0b1111;
   let mut pipeline = Pipeline {
      device: device.expose_provenance(),
      generation,
      vertex: 0,
      pixel: 0,
      state: 0,
      uniforms: 0,
      blend: 0,
      picture: [0; 2],
   };
   let mut out = std::ptr::null_mut();
   // SAFETY: `device` is live, the bytecode slices are valid, and `out` is
   // writable. Each created object's reference moves into `pipeline`.
   unsafe {
      let hr = method::<CreateShaderFn>(device, dev::CREATE_VERTEX_SHADER)(
         device,
         bytecode.vertex.as_ptr(),
         bytecode.vertex.len(),
         std::ptr::null_mut(),
         &raw mut out,
      );
      pipeline.vertex = out.expose_provenance();
      if hr < 0 {
         pipeline.release();
         return Err(format!("CreateVertexShader failed ({hr:#x})"));
      }
      out = std::ptr::null_mut();
      let hr = method::<CreateShaderFn>(device, dev::CREATE_PIXEL_SHADER)(
         device,
         bytecode.pixel.as_ptr(),
         bytecode.pixel.len(),
         std::ptr::null_mut(),
         &raw mut out,
      );
      pipeline.pixel = out.expose_provenance();
      if hr < 0 {
         pipeline.release();
         return Err(format!("CreatePixelShader failed ({hr:#x})"));
      }
      out = std::ptr::null_mut();
      if let Some(state) = &bytecode.state {
         let hr = method::<CreateShaderFn>(device, dev::CREATE_PIXEL_SHADER)(
            device,
            state.as_ptr(),
            state.len(),
            std::ptr::null_mut(),
            &raw mut out,
         );
         pipeline.state = out.expose_provenance();
         if hr < 0 {
            pipeline.release();
            return Err(format!(
               "CreatePixelShader failed for the state pass ({hr:#x})"
            ));
         }
         out = std::ptr::null_mut();
      }
      let desc = BufferDesc {
         byte_width:      u32::try_from(size_of::<Uniforms>()).unwrap_or(32),
         usage:           USAGE_DEFAULT,
         bind_flags:      BIND_CONSTANT_BUFFER,
         cpu_access:      0,
         misc_flags:      0,
         structure_bytes: 0,
      };
      let hr = method::<CreateBufferFn>(device, dev::CREATE_BUFFER)(
         device,
         &raw const desc,
         std::ptr::null(),
         &raw mut out,
      );
      pipeline.uniforms = out.expose_provenance();
      if hr < 0 {
         pipeline.release();
         return Err(format!("CreateBuffer failed ({hr:#x})"));
      }
      out = std::ptr::null_mut();
      let target = TargetBlend {
         enable:     1,
         src:        BLEND_SRC_ALPHA,
         dest:       BLEND_ZERO,
         op:         BLEND_OP_ADD,
         src_alpha:  BLEND_ONE,
         dest_alpha: BLEND_ZERO,
         op_alpha:   BLEND_OP_ADD,
         write_mask: WRITE_ALL,
      };
      let desc = BlendDesc {
         alpha_to_coverage: 0,
         independent:       0,
         targets:           [target; 8],
      };
      let hr = method::<CreateBlendFn>(device, dev::CREATE_BLEND_STATE)(
         device,
         &raw const desc,
         &raw mut out,
      );
      pipeline.blend = out.expose_provenance();
      if hr < 0 {
         pipeline.release();
         return Err(format!("CreateBlendState failed ({hr:#x})"));
      }
      if let Some(picture) = &bytecode.image
         && let Err(err) = make_picture(device, picture, &mut pipeline.picture)
      {
         pipeline.release();
         return Err(err);
      }
   }
   Ok(pipeline)
}

/// Uploads `picture` to `device` as a texture that never changes, and makes
/// the view shaders read it through, into `out` as texture then view.
///
/// # Safety
///
/// `device` is a live `ID3D11Device`.
unsafe fn make_picture(device: Obj, picture: &Picture, out: &mut [usize; 2]) -> Result<(), String> {
   type CreateTextureFn =
      unsafe extern "system" fn(Obj, *const Texture2dDesc, *const SubresourceData, *mut Obj) -> i32;
   type CreateViewFn = unsafe extern "system" fn(Obj, Obj, *const c_void, *mut Obj) -> i32;
   const FORMAT_R8G8B8A8_UNORM: u32 = 28;
   const USAGE_IMMUTABLE: u32 = 1;
   const BIND_SHADER_RESOURCE: u32 = 0x8;
   let row_pitch = picture
      .width
      .checked_mul(4)
      .ok_or("the picture is too wide")?;
   let fits = usize::try_from(u64::from(row_pitch) * u64::from(picture.height))
      .is_ok_and(|len| len > 0 && len == picture.rgba.len());
   if !fits {
      return Err(format!("the {picture:?} doesn't hold its pixels"));
   }
   let desc = Texture2dDesc {
      width: picture.width,
      height: picture.height,
      mip_levels: 1,
      array_size: 1,
      format: FORMAT_R8G8B8A8_UNORM,
      samples: [1, 0],
      usage: USAGE_IMMUTABLE,
      bind_flags: BIND_SHADER_RESOURCE,
      ..Texture2dDesc::default()
   };
   let data = SubresourceData {
      data: picture.rgba.as_ptr().cast(),
      row_pitch,
      slice_pitch: 0,
   };
   let mut texture = std::ptr::null_mut();
   // SAFETY: `device` is live, `data` points at `height` rows of
   // `row_pitch` bytes (checked above) that outlive the call, and the out
   // pointers are writable. Each created object's reference moves into `out`.
   unsafe {
      let hr = method::<CreateTextureFn>(device, dev::CREATE_TEXTURE2D)(
         device,
         &raw const desc,
         &raw const data,
         &raw mut texture,
      );
      out[0] = texture.expose_provenance();
      if hr < 0 {
         return Err(format!("CreateTexture2D failed for the picture ({hr:#x})"));
      }
      let mut view = std::ptr::null_mut();
      let hr = method::<CreateViewFn>(device, dev::CREATE_SHADER_RESOURCE_VIEW)(
         device,
         texture,
         std::ptr::null(),
         &raw mut view,
      );
      out[1] = view.expose_provenance();
      if hr < 0 {
         return Err(format!(
            "CreateShaderResourceView failed for the picture ({hr:#x})"
         ));
      }
   }
   Ok(())
}

/// Size of the texture behind a render target view.
///
/// # Safety
///
/// `view` is a live `ID3D11RenderTargetView`.
unsafe fn view_size(view: Obj) -> Option<(u32, u32)> {
   type GetResourceFn = unsafe extern "system" fn(Obj, *mut Obj);
   type GetTypeFn = unsafe extern "system" fn(Obj, *mut u32);
   type GetDescFn = unsafe extern "system" fn(Obj, *mut Texture2dDesc);
   let mut resource = std::ptr::null_mut();
   // SAFETY: `view` is live; `GetResource` adds a reference released below,
   // and `GetDesc` is only called once the resource says it's a 2D texture,
   // whose interface extends `ID3D11Resource`'s vtable.
   unsafe {
      method::<GetResourceFn>(view, VIEW_GET_RESOURCE)(view, &raw mut resource);
      if resource.is_null() {
         return None;
      }
      let mut kind = 0;
      method::<GetTypeFn>(resource, RESOURCE_GET_TYPE)(resource, &raw mut kind);
      let mut desc = Texture2dDesc::default();
      if kind == RESOURCE_DIMENSION_TEXTURE2D {
         method::<GetDescFn>(resource, TEXTURE2D_GET_DESC)(resource, &raw mut desc);
      }
      release(resource);
      (desc.width > 0 && desc.height > 0).then_some((desc.width, desc.height))
   }
}

/// Pipeline state this draw changes, put back afterwards so GPUI's own
/// draws see exactly what they set.
struct Saved {
   targets:   [Obj; 2],
   blend:     Obj,
   factor:    [f32; 4],
   mask:      u32,
   raster:    Obj,
   viewport:  Viewport,
   viewports: u32,
   topology:  u32,
   layout:    Obj,
   vertex:    Obj,
   pixel:     Obj,
   constant:  Obj,
   /// What `t1` and `t2` read.
   resources: [Obj; 2],
}

impl Saved {
   /// # Safety
   ///
   /// `c` is a live device context.
   unsafe fn take(c: Obj) -> Self {
      type GetTargetsFn = unsafe extern "system" fn(Obj, u32, *mut Obj, *mut Obj);
      type GetBlendFn = unsafe extern "system" fn(Obj, *mut Obj, *mut [f32; 4], *mut u32);
      type GetObjFn = unsafe extern "system" fn(Obj, *mut Obj);
      type GetViewportsFn = unsafe extern "system" fn(Obj, *mut u32, *mut Viewport);
      type GetTopologyFn = unsafe extern "system" fn(Obj, *mut u32);
      type GetShaderFn = unsafe extern "system" fn(Obj, *mut Obj, *mut Obj, *mut u32);
      type GetBuffersFn = unsafe extern "system" fn(Obj, u32, u32, *mut Obj);
      type GetResourcesFn = unsafe extern "system" fn(Obj, u32, u32, *mut Obj);
      let mut saved = Self {
         targets:   [std::ptr::null_mut(); 2],
         blend:     std::ptr::null_mut(),
         factor:    [0.0; 4],
         mask:      0,
         raster:    std::ptr::null_mut(),
         viewport:  Viewport::default(),
         viewports: 1,
         topology:  0,
         layout:    std::ptr::null_mut(),
         vertex:    std::ptr::null_mut(),
         pixel:     std::ptr::null_mut(),
         constant:  std::ptr::null_mut(),
         resources: [std::ptr::null_mut(); 2],
      };
      // SAFETY: every out pointer is valid for the count passed; each getter
      // adds a reference that `restore` gives back.
      unsafe {
         method::<GetTargetsFn>(c, ctx::OM_GET_RENDER_TARGETS)(
            c,
            1,
            &raw mut saved.targets[0],
            &raw mut saved.targets[1],
         );
         method::<GetBlendFn>(c, ctx::OM_GET_BLEND_STATE)(
            c,
            &raw mut saved.blend,
            &raw mut saved.factor,
            &raw mut saved.mask,
         );
         method::<GetObjFn>(c, ctx::RS_GET_STATE)(c, &raw mut saved.raster);
         method::<GetViewportsFn>(c, ctx::RS_GET_VIEWPORTS)(
            c,
            &raw mut saved.viewports,
            &raw mut saved.viewport,
         );
         method::<GetTopologyFn>(c, ctx::IA_GET_PRIMITIVE_TOPOLOGY)(c, &raw mut saved.topology);
         method::<GetObjFn>(c, ctx::IA_GET_INPUT_LAYOUT)(c, &raw mut saved.layout);
         method::<GetShaderFn>(c, ctx::VS_GET_SHADER)(
            c,
            &raw mut saved.vertex,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
         );
         method::<GetShaderFn>(c, ctx::PS_GET_SHADER)(
            c,
            &raw mut saved.pixel,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
         );
         method::<GetBuffersFn>(c, ctx::PS_GET_CONSTANT_BUFFERS)(c, 0, 1, &raw mut saved.constant);
         method::<GetResourcesFn>(c, ctx::PS_GET_SHADER_RESOURCES)(
            c,
            BUFFER_SLOT,
            2,
            saved.resources.as_mut_ptr(),
         );
      }
      saved
   }

   /// # Safety
   ///
   /// `c` is the live device context `take` read.
   unsafe fn restore(self, c: Obj) {
      // SAFETY: puts back the objects `take` read, then drops the references
      // the getters added.
      unsafe {
         set_targets(c, self.targets[0], self.targets[1]);
         method::<unsafe extern "system" fn(Obj, Obj, *const [f32; 4], u32)>(
            c,
            ctx::OM_SET_BLEND_STATE,
         )(c, self.blend, &raw const self.factor, self.mask);
         method::<unsafe extern "system" fn(Obj, Obj)>(c, ctx::RS_SET_STATE)(c, self.raster);
         method::<unsafe extern "system" fn(Obj, u32, *const Viewport)>(c, ctx::RS_SET_VIEWPORTS)(
            c,
            self.viewports.min(1),
            &raw const self.viewport,
         );
         method::<unsafe extern "system" fn(Obj, u32)>(c, ctx::IA_SET_PRIMITIVE_TOPOLOGY)(
            c,
            self.topology,
         );
         method::<unsafe extern "system" fn(Obj, Obj)>(c, ctx::IA_SET_INPUT_LAYOUT)(c, self.layout);
         set_shader(c, ctx::VS_SET_SHADER, self.vertex);
         set_shader(c, ctx::PS_SET_SHADER, self.pixel);
         set_constants(c, self.constant);
         set_resource(c, BUFFER_SLOT, self.resources[0]);
         set_resource(c, IMAGE_SLOT, self.resources[1]);
         for obj in [
            self.targets[0],
            self.targets[1],
            self.blend,
            self.raster,
            self.layout,
            self.vertex,
            self.pixel,
            self.constant,
            self.resources[0],
            self.resources[1],
         ] {
            release(obj);
         }
      }
   }
}

/// # Safety
///
/// `c` is a live context and `target`/`depth` are null or live views.
unsafe fn set_targets(c: Obj, target: Obj, depth: Obj) {
   let count = u32::from(!target.is_null());
   // SAFETY: forwarded from the caller; `target` is read for `count` views.
   unsafe {
      method::<unsafe extern "system" fn(Obj, u32, *const Obj, Obj)>(c, ctx::OM_SET_RENDER_TARGETS)(
         c,
         count,
         &raw const target,
         depth,
      );
   }
}

/// # Safety
///
/// `c` is a live context and `shader` is null or a live shader of the kind
/// `slot` sets.
unsafe fn set_shader(c: Obj, slot: usize, shader: Obj) {
   // SAFETY: forwarded from the caller.
   unsafe {
      method::<unsafe extern "system" fn(Obj, Obj, *const Obj, u32)>(c, slot)(
         c,
         shader,
         std::ptr::null(),
         0,
      );
   }
}

/// # Safety
///
/// `c` is a live context and `buffer` is null or a live buffer.
unsafe fn set_constants(c: Obj, buffer: Obj) {
   // SAFETY: forwarded from the caller.
   unsafe {
      method::<unsafe extern "system" fn(Obj, u32, u32, *const Obj)>(
         c,
         ctx::PS_SET_CONSTANT_BUFFERS,
      )(c, 0, 1, &raw const buffer);
   }
}

/// The buffer's views for this frame's `state` pass.
struct Pass {
   /// What `state` draws into.
   target:   Obj,
   /// What it reads: the frame before.
   previous: Obj,
   /// What the main pass reads: the texture `target` draws.
   current:  Obj,
   frame:    u32,
}

/// The views of `renderer`'s buffer for this frame, making the buffer first
/// when the device, the theme or the size changed, and moving it on a frame.
///
/// # Safety
///
/// `c` is a live context of the live `device`, outside any armed clear.
unsafe fn next_buffer(
   c: Obj,
   device: Obj,
   renderer: usize,
   generation: u64,
   size: (u32, u32),
) -> Result<Pass, String> {
   let mut held = BUFFERS.lock().unwrap_or_else(PoisonError::into_inner);
   if let Some(at) = held.iter().position(|b| b.renderer == renderer) {
      let mine = held.remove(at);
      if mine.device == device.addr() && mine.generation == generation && mine.size == size {
         held.push(mine);
      } else {
         mine.release();
      }
   }
   if held.last().is_none_or(|b| b.renderer != renderer) {
      if held.len() >= MAX_BUFFERS {
         held.remove(0).release();
      }
      // SAFETY: forwarded from the caller.
      held.push(unsafe { make_buffer(c, device, renderer, generation, size) }?);
   }
   let buffer = held.last_mut().ok_or("no buffer")?;
   let next = buffer.next;
   let pass = Pass {
      target:   buffer.targets[next] as Obj,
      previous: buffer.views[1 - next] as Obj,
      current:  buffer.views[next] as Obj,
      frame:    buffer.frame,
   };
   buffer.next = 1 - next;
   buffer.frame = buffer.frame.saturating_add(1);
   drop(held);
   // Only this render thread replaces the buffer, so its views outlive the
   // draw.
   Ok(pass)
}

/// # Safety
///
/// `c` is a live context and `view` is null or a live shader resource view.
unsafe fn set_resource(c: Obj, slot: u32, view: Obj) {
   // SAFETY: forwarded from the caller.
   unsafe {
      method::<unsafe extern "system" fn(Obj, u32, u32, *const Obj)>(
         c,
         ctx::PS_SET_SHADER_RESOURCES,
      )(c, slot, 1, &raw const view);
   }
}

/// The pipeline's objects one draw uses.
struct Objects {
   device:    Obj,
   vertex:    Obj,
   pixel:     Obj,
   state:     Obj,
   constants: Obj,
   blend:     Obj,
   /// The view of the theme's picture, null without one.
   picture:   Obj,
}

/// The pipeline drawing `generation` on `c`'s device, built again when the
/// device or the theme changed.
///
/// # Safety
///
/// `c` is GPUI's live device context, on the render thread.
unsafe fn objects(c: Obj, generation: u64, bytecode: &Bytecode) -> Result<Objects, Stop> {
   let mut slot = PIPELINE.lock().unwrap_or_else(PoisonError::into_inner);
   let mut device = std::ptr::null_mut();
   // SAFETY: `c` is live; `GetDevice` adds a reference that either moves into
   // a new pipeline or is released here.
   unsafe {
      method::<unsafe extern "system" fn(Obj, *mut Obj)>(c, ctx::GET_DEVICE)(c, &raw mut device);
   }
   if device.is_null() {
      return Err("the context has no device".into());
   }
   let current = slot
      .as_ref()
      .is_some_and(|p| p.device == device.addr() && p.generation == generation);
   if current {
      // SAFETY: the pipeline already holds its own reference to `device`.
      unsafe { release(device) };
   } else {
      if let Some(old) = slot.take() {
         // SAFETY: the pipeline still holds its reference to its device.
         let reason = unsafe { removed_reason(old.device as Obj) };
         // Only a device Windows removed was lost; another one alone may be
         // another window's.
         let lost = old.device != device.addr() && old.generation == generation && reason != 0;
         let hung = lost && reason == DEVICE_HUNG;
         old.release();
         if lost && (hung || lost_again(generation)) {
            // SAFETY: the reference `GetDevice` added.
            unsafe { release(device) };
            return Err(Stop::Hung);
         }
      }
      // SAFETY: `device` is live and its reference moves into the pipeline.
      *slot = Some(unsafe { build(device, generation, bytecode) }?);
   }
   let objects = slot
      .as_ref()
      .map(|p| {
         Objects {
            device:    p.device as Obj,
            vertex:    p.vertex as Obj,
            pixel:     p.pixel as Obj,
            state:     p.state as Obj,
            constants: p.uniforms as Obj,
            blend:     p.blend as Obj,
            picture:   p.picture[1] as Obj,
         }
      })
      .ok_or("no pipeline")?;
   drop(slot);
   // Only this render thread replaces the pipeline, so its objects outlive
   // the draw.
   Ok(objects)
}

/// Why `device` was removed, 0 while it wasn't.
///
/// # Safety
///
/// `device` is a live `ID3D11Device` reference.
unsafe fn removed_reason(device: Obj) -> i32 {
   // SAFETY: `device` is live.
   unsafe {
      method::<unsafe extern "system" fn(Obj) -> i32>(device, dev::GET_DEVICE_REMOVED_REASON)(
         device,
      )
   }
}

/// Notes that the device was lost while `generation` drew, saying whether it
/// already was a little before.
fn lost_again(generation: u64) -> bool {
   static LAST: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
   let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
   let again = last.is_some_and(|(lost, at)| lost == generation && at.elapsed() < LOSS_WINDOW);
   *last = Some((generation, Instant::now()));
   again
}

/// Draws the background into `view`.
///
/// # Safety
///
/// `c` is GPUI's live device context and `view` the render target it just
/// cleared, on the render thread.
#[expect(
   clippy::cast_precision_loss,
   reason = "render targets are far below 2^24 pixels wide"
)]
unsafe fn draw(
   c: Obj,
   view: Obj,
   renderer: usize,
   job: &Job,
   bytecode: &Bytecode,
) -> Result<(), Stop> {
   // SAFETY: `view` is live.
   let (width, height) = unsafe { view_size(view) }.ok_or("the cleared target has no 2D size")?;
   // SAFETY: forwarded from the caller.
   let Objects {
      device,
      vertex,
      pixel,
      state,
      constants,
      blend,
      picture,
   } = unsafe { objects(c, job.generation, bytecode) }?;
   let small = buffer_size(bytecode.resolution, (width, height));
   let buffer = if state.is_null() {
      drop_buffer();
      None
   } else {
      // SAFETY: `c` is live, of the pipeline's live device.
      Some(unsafe { next_buffer(c, device, renderer, job.generation, small) }?)
   };
   let mut uniforms =
      window::uniforms(renderer, width, height, job.time).shrunk(bytecode.resolution, small);
   if let Some(pass) = &buffer {
      uniforms.frame = pass.frame as f32;
   }
   let set_viewport = |(width, height): (u32, u32)| {
      let viewport = Viewport {
         width: width as f32,
         height: height as f32,
         max_depth: 1.0,
         ..Viewport::default()
      };
      // SAFETY: `c` is live and `viewport` outlives the call.
      unsafe {
         method::<unsafe extern "system" fn(Obj, u32, *const Viewport)>(c, ctx::RS_SET_VIEWPORTS)(
            c,
            1,
            &raw const viewport,
         );
      }
   };
   // SAFETY: `c` is live, the pipeline's objects belong to its device, and
   // every pointer passed outlives the call. State is put back afterwards.
   unsafe {
      method::<unsafe extern "system" fn(Obj, Obj, u32, *const c_void, *const c_void, u32, u32)>(
         c,
         ctx::UPDATE_SUBRESOURCE,
      )(
         c,
         constants,
         0,
         std::ptr::null(),
         (&raw const uniforms).cast(),
         0,
         0,
      );
      let saved = Saved::take(c);
      let set_blend = |state: Obj| {
         method::<unsafe extern "system" fn(Obj, Obj, *const [f32; 4], u32)>(
            c,
            ctx::OM_SET_BLEND_STATE,
         )(c, state, std::ptr::null(), u32::MAX);
      };
      method::<unsafe extern "system" fn(Obj, Obj)>(c, ctx::RS_SET_STATE)(c, std::ptr::null_mut());
      method::<unsafe extern "system" fn(Obj, Obj)>(c, ctx::IA_SET_INPUT_LAYOUT)(
         c,
         std::ptr::null_mut(),
      );
      method::<unsafe extern "system" fn(Obj, u32)>(c, ctx::IA_SET_PRIMITIVE_TOPOLOGY)(
         c,
         TOPOLOGY_TRIANGLELIST,
      );
      set_shader(c, ctx::VS_SET_SHADER, vertex);
      set_constants(c, constants);
      // Null without a picture, so a shader never reads GPUI's textures.
      set_resource(c, IMAGE_SLOT, picture);
      if let Some(pass) = &buffer {
         // Nothing is armed, so the hook passes this clear on.
         let blank = buffer_blank(bytecode.resolution, job.fallback);
         method::<ClearFn>(c, ctx::CLEAR_RENDER_TARGET_VIEW)(c, pass.target, &raw const blank);
         // `state` draws into one texture, unblended, reading the other.
         set_targets(c, pass.target, std::ptr::null_mut());
         set_viewport(small);
         set_blend(std::ptr::null_mut());
         set_shader(c, ctx::PS_SET_SHADER, state);
         set_resource(c, BUFFER_SLOT, pass.previous);
         method::<unsafe extern "system" fn(Obj, u32, u32)>(c, ctx::DRAW)(c, 3, 0);
      }
      set_targets(c, view, std::ptr::null_mut());
      set_viewport((width, height));
      if let Some(pass) = &buffer {
         set_resource(c, BUFFER_SLOT, pass.current);
      }
      set_blend(blend);
      set_shader(c, ctx::PS_SET_SHADER, pixel);
      method::<unsafe extern "system" fn(Obj, u32, u32)>(c, ctx::DRAW)(c, 3, 0);
      saved.restore(c);
   }
   Ok(())
}

#[cfg(test)]
mod tests {
   use std::sync::Arc;

   use super::*;
   use crate::{
      css::Placed,
      shader,
   };

   #[link(name = "d3d11")]
   unsafe extern "system" {
      fn D3D11CreateDevice(
         adapter: Obj,
         driver: u32,
         software: *mut c_void,
         flags: u32,
         levels: *const u32,
         level_count: u32,
         sdk: u32,
         device: *mut Obj,
         level: *mut u32,
         context: *mut Obj,
      ) -> i32;
   }

   type CreateTextureFn =
      unsafe extern "system" fn(Obj, *const Texture2dDesc, *const c_void, *mut Obj) -> i32;
   type CreateViewFn = unsafe extern "system" fn(Obj, Obj, *const c_void, *mut Obj) -> i32;
   type CopyFn = unsafe extern "system" fn(Obj, Obj, Obj);
   type MapFn = unsafe extern "system" fn(Obj, Obj, u32, u32, u32, *mut Mapped) -> i32;
   type UnmapFn = unsafe extern "system" fn(Obj, Obj, u32);

   /// The `ID3D11DeviceContext` slot only the test uses.
   const COPY_RESOURCE: usize = 47;

   /// The pipeline and buffer are global, so tests draw one at a time.
   static SERIAL: Mutex<()> = Mutex::new(());

   #[repr(C)]
   struct Mapped {
      data:        *mut u8,
      row_pitch:   u32,
      depth_pitch: u32,
   }

   /// Clears a 64x32 BGRA target on a WARP device the way the clear hook
   /// does and draws `wgsl` over it, `frames` times, then returns its pixel
   /// at (x, y) as BGRA.
   fn render(wgsl: &str, frames: u32, x: u32, y: u32) -> [u8; 4] {
      render_at(wgsl, 100, frames, x, y)
   }

   /// [`render`] with the shader drawn at `resolution` percent of the
   /// target's size.
   fn render_at(wgsl: &str, resolution: u8, frames: u32, x: u32, y: u32) -> [u8; 4] {
      render_with(wgsl, resolution, None, frames, x, y)
   }

   /// [`render_at`] with `image` as the theme's picture.
   fn render_with(
      wgsl: &str,
      resolution: u8,
      image: Option<Picture>,
      frames: u32,
      x: u32,
      y: u32,
   ) -> [u8; 4] {
      render_in(
         wgsl,
         resolution,
         image.map(|picture| (picture, Vec::new())),
         1,
         frames,
         x,
         y,
      )
   }

   /// [`render_with`], each frame drawn by `windows` renderers in turn into
   /// the same target, the picture packed from those `Placed` in it.
   fn render_in(
      wgsl: &str,
      resolution: u8,
      image: Option<(Picture, Vec<Placed>)>,
      windows: usize,
      frames: u32,
      x: u32,
      y: u32,
   ) -> [u8; 4] {
      const DRIVER_WARP: u32 = 5;
      const SDK_VERSION: u32 = 7;
      const FORMAT_B8G8R8A8: u32 = 87;
      const BIND_RENDER_TARGET: u32 = 0x20;
      const USAGE_STAGING: u32 = 3;
      const CPU_READ: u32 = 0x2_0000;
      const MAP_READ: u32 = 1;
      let source = crate::css::ShaderSource {
         code:   wgsl.to_owned(),
         line:   1,
         params: Vec::new(),
         images: image
            .as_ref()
            .map_or_else(Vec::new, |(_, placed)| placed.clone()),
      };
      let hlsl = shader::translate(&source, resolution).expect("valid WGSL");
      let mut bytecode = shader::compile(&hlsl).expect("D3DCompile");
      bytecode.image = image.map(|(picture, _)| picture);
      let job = Job {
         generation: 1,
         program:    Program::Ready(Arc::new(bytecode)),
         fallback:   [0.0, 0.0, 0.0, 1.0],
         time:       0.0,
      };
      let Program::Ready(bytecode) = &job.program else {
         unreachable!()
      };
      let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
      let mut device = std::ptr::null_mut();
      let mut context = std::ptr::null_mut();
      let mut level = 0;
      // SAFETY: test-only D3D11 calls on objects created here, with valid
      // out pointers; every object is released at the end.
      unsafe {
         let hr = D3D11CreateDevice(
            std::ptr::null_mut(),
            DRIVER_WARP,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0,
            SDK_VERSION,
            &raw mut device,
            &raw mut level,
            &raw mut context,
         );
         assert!(hr >= 0, "WARP device: {hr:#x}");
         let mut desc = Texture2dDesc {
            width: 64,
            height: 32,
            mip_levels: 1,
            array_size: 1,
            format: FORMAT_B8G8R8A8,
            samples: [1, 0],
            bind_flags: BIND_RENDER_TARGET,
            ..Texture2dDesc::default()
         };
         let create_texture = method::<CreateTextureFn>(device, dev::CREATE_TEXTURE2D);
         let mut texture = std::ptr::null_mut();
         assert!(create_texture(device, &raw const desc, std::ptr::null(), &raw mut texture) >= 0);
         let mut view = std::ptr::null_mut();
         let create_view = method::<CreateViewFn>(device, dev::CREATE_RENDER_TARGET_VIEW);
         assert!(create_view(device, texture, std::ptr::null(), &raw mut view) >= 0);
         desc.usage = USAGE_STAGING;
         desc.bind_flags = 0;
         desc.cpu_access = CPU_READ;
         let mut staging = std::ptr::null_mut();
         assert!(create_texture(device, &raw const desc, std::ptr::null(), &raw mut staging) >= 0);

         let clear = method::<ClearFn>(context, ctx::CLEAR_RENDER_TARGET_VIEW);
         for _ in 0..frames {
            for renderer in 1..=windows {
               clear(context, view, &raw const job.fallback);
               draw(context, view, renderer, &job, bytecode).expect("draw");
            }
         }

         method::<CopyFn>(context, COPY_RESOURCE)(context, staging, texture);
         let mut mapped = Mapped {
            data:        std::ptr::null_mut(),
            row_pitch:   0,
            depth_pitch: 0,
         };
         let map = method::<MapFn>(context, ctx::MAP);
         assert!(map(context, staging, 0, MAP_READ, 0, &raw mut mapped) >= 0);
         let at = mapped.data.add((y * mapped.row_pitch + x * 4) as usize);
         let pixel = [*at, *at.add(1), *at.add(2), *at.add(3)];
         method::<UnmapFn>(context, ctx::UNMAP)(context, staging, 0);
         drop_pipeline();
         for obj in [staging, view, texture, context, device] {
            release(obj);
         }
         pixel
      }
   }

   #[test]
   fn the_drawing_clear_comes_from_the_closest_template() {
      let live = (0..64).collect::<Vec<usize>>();
      let mut near = live.clone();
      near[ctx::CLEAR_RENDER_TARGET_VIEW] = 500;
      near[60] = 501;
      let mut far = vec![7; 64];
      far[0] = 0;
      far[ctx::CLEAR_RENDER_TARGET_VIEW] = 600;
      let words = [vec![9; 3], far, vec![9; 5], near].concat();
      assert_eq!(closest_clear(&words, &live), Some(500));
      assert_eq!(closest_clear(&[0; 70], &live), None);
   }

   #[test]
   fn draws_the_shader_color_premultiplied_by_its_alpha() {
      let pixel = render(
         "@fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
          vec4f(1.0, 0.5, 0.0, 0.25); }",
         1,
         10,
         20,
      );
      // BGRA: the shader's blue 0, green 0.5 and red 1 times its alpha 0.25,
      // then that alpha, in place of the opaque clear.
      assert_eq!(pixel, [0, 32, 64, 64]);
   }

   #[test]
   fn a_state_pass_builds_on_the_frame_before() {
      // Each frame adds a quarter to the buffer; the main pass shows it in
      // red and the frame count in green.
      let pixel = render(
         "@fragment fn state(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
          sunbird_buffer(pos.xy) + vec4f(0.25); }
          @fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
          vec4f(sunbird_buffer(pos.xy).r, sunbird.frame / 5.0, 0.0, 1.0); }",
         3,
         10,
         20,
      );
      // BGRA: three quarters in red, frame 2 of the third draw over 5 in
      // green.
      assert_eq!(pixel, [0, 102, 191, 255]);
   }

   #[test]
   fn each_window_keeps_its_own_state() {
      // Two windows drawn in turn, three frames each: the last one drawn
      // shows its own three, as if it were alone.
      let pixel = render_in(
         "@fragment fn state(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
          sunbird_buffer(pos.xy) + vec4f(0.25); }
          @fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
          vec4f(sunbird_buffer(pos.xy).r, sunbird.frame / 5.0, 0.0, 1.0); }",
         100,
         None,
         2,
         3,
         10,
         20,
      );
      assert_eq!(pixel, [0, 102, 191, 255]);
   }

   #[test]
   fn a_lower_resolution_is_stretched_over_the_window() {
      // A red ramp across the window, and in green the width the shader
      // sees out of the target's 64.
      let ramp = "@fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
                  vec4f(pos.x / sunbird.resolution.x, sunbird.resolution.x / 64.0, 0.0, 1.0); }";
      let full = render(ramp, 1, 20, 20);
      let half = render_at(ramp, 50, 1, 20, 20);
      // BGRA: the ramp lands where it would at full size, from half as
      // many pixels, and the shader saw a 32 pixel wide window.
      assert_eq!(full[1], 255);
      assert_eq!(half[1], 128);
      assert!(full[2].abs_diff(half[2]) <= 1, "{full:?} {half:?}");
      assert_eq!(half[3], 255);
   }

   #[test]
   fn the_shader_reads_the_local_date() {
      // Red when every field of `date` is in its range, which a `vec4f`
      // read from the wrong place in the constant buffer wouldn't be.
      let check = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let d = sunbird.date;
   let year = step(2024.0, d.x) * step(d.x, 2200.0);
   let month = step(0.0, d.y) * step(d.y, 11.0);
   let day = step(1.0, d.z) * step(d.z, 31.0);
   let seconds = step(0.0, d.w) * step(d.w, 86401.0);
   return vec4f(year * month * day * seconds, 0.0, 0.0, 1.0);
}
";
      assert_eq!(render(check, 1, 10, 10)[2], 255);
   }

   /// A 2x1 picture, red then blue.
   fn red_blue() -> Picture {
      Picture {
         width:  2,
         height: 1,
         rgba:   vec![255, 0, 0, 255, 0, 0, 255, 255],
      }
   }

   #[test]
   fn the_shader_reads_the_picture() {
      // Red where the left pixel's center is, half red and half blue between
      // the two, and the picture's width over 4 in blue.
      let shader = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let left = sunbird_image(vec2f(0.25, 0.5));
   let middle = sunbird_image(vec2f(0.5, 0.5));
   return vec4f(left.r, middle.b, sunbird_image_size().x / 4.0, 1.0);
}
";
      let [blue, green, red, alpha] = render_with(shader, 100, Some(red_blue()), 1, 10, 10);
      assert_eq!((red, alpha), (255, 255));
      assert!(green.abs_diff(128) <= 1, "{green}");
      assert!(blue.abs_diff(128) <= 1, "{blue}");
   }

   #[test]
   fn a_covering_picture_fills_the_window() {
      // The 64x32 target and the 2x1 picture have the same shape, so the
      // left half of the window is red and the right half blue.
      let cover = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   return sunbird_image(sunbird_cover(pos.xy));
}
";
      let left = render_with(cover, 100, Some(red_blue()), 1, 4, 16);
      let right = render_with(cover, 100, Some(red_blue()), 1, 60, 16);
      // BGRA.
      assert_eq!(left, [0, 0, 255, 255]);
      assert_eq!(right, [255, 0, 0, 255]);
   }

   #[test]
   fn named_pictures_read_only_their_own_pixels() {
      // A green picture packed beside the red and blue one: reading past
      // either one's edge stays inside it.
      let green = Picture {
         width:  1,
         height: 1,
         rgba:   vec![0, 255, 0, 255],
      };
      let (picture, rects) = crate::picture::pack(vec![red_blue(), green]);
      let placed = ["", "grass"]
         .into_iter()
         .zip(rects)
         .map(|(name, rect)| {
            Placed {
               name: name.to_owned(),
               rect,
            }
         })
         .collect();
      let shader = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let right = sunbird_image(vec2f(1.5, 0.5));
   let grass = sunbird_image_grass(vec2f(-1.0, 0.5));
   return vec4f(right.r, grass.g, right.b, sunbird_image_grass_size().x);
}
";
      let pixel = render_in(shader, 100, Some((picture, placed)), 1, 1, 10, 10);
      // BGRA: blue from the right edge of the first, green from the second,
      // no red from either.
      assert_eq!(pixel, [255, 255, 0, 255]);
   }
}
