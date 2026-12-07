//! Background shaders on Apple silicon Macs, drawn with Metal in a layer of
//! Sunbird's own under each Discord window's. GPUI draws a window into the
//! `CAMetalLayer` backing its view and clears it first: to opaque black
//! while that layer is opaque, to transparent black once it isn't. So this
//! puts a view hosting another `CAMetalLayer` under GPUI's, draws the shader
//! there from a thread of its own, and once it shows makes GPUI's layer
//! transparent: the UI still lands on top, and themes let the shader show
//! through translucent background tokens. Nothing of GPUI is hooked or
//! located, and the background moves without GPUI drawing a frame.
//!
//! Only titled or opaque windows get one, so transparent popups stay as
//! they are. While the shader compiles, or after it failed, the layer shows
//! the theme's opaque base color. Unlike on Windows and Linux, an alpha
//! below 1 doesn't show the desktop, and `sunbird.audio` stays 0.
//!
//! `AppKit` is only used on the main thread, which the render thread asks
//! once a frame where the windows are, through the main dispatch queue
//! GPUI's run loop drains. Metal and `nextDrawable` are used from the render
//! thread, as they are made for.

use std::{
   cell::RefCell,
   collections::HashMap,
   ffi::{
      CStr,
      CString,
      c_char,
      c_void,
   },
   ptr::{
      self,
      NonNull,
   },
   sync::{
      atomic::{
         AtomicBool,
         AtomicU64,
         Ordering,
      },
      mpsc,
   },
   time::{
      Duration,
      Instant,
   },
};

use crate::{
   background::{
      Job,
      Program,
      active,
      cannot_draw,
      cannot_draw_for,
      fail,
      hung,
      job,
   },
   clock,
   events,
   picture::Picture,
   shader::{
      Bytecode,
      MSL_BUFFER,
      MSL_IMAGE,
      MSL_SUNBIRD,
      Uniforms,
      buffer_blank,
      buffer_size,
   },
};

/// The render thread draws at most this often, 120 times a second, in case
/// `nextDrawable` doesn't hold it to the display's pace.
const FRAME: Duration = Duration::from_micros(8_333);
/// How long the render thread rests while no window shows.
const IDLE: Duration = Duration::from_millis(100);
/// How long the render thread waits for the main thread.
const MAIN_WAIT: Duration = Duration::from_millis(500);
/// `MTLCommandBufferError` codes that mean the GPU gave up on a shader:
/// internal (how Apple silicon's watchdog reports work holding up the
/// display), timeout, page fault and access revoked.
const GAVE_UP: [isize; 4] = [1, 2, 3, 4];
/// Frames in a row a window may get no drawable or fail to draw the plain
/// background, half a second or more, before Metal is taken to be unable to
/// draw it.
const MISSES: u32 = 60;
/// The largest drawable Metal makes on a side.
const MAX_SIDE: f64 = 16_384.0;

/// `MTLPixelFormatRGBA8Unorm`, the picture's.
const RGBA8: usize = 70;
/// `MTLPixelFormatBGRA8Unorm`, the window's, as GPUI's.
const BGRA8: usize = 80;
/// `MTLPixelFormatRGBA16Float`, the buffer's, as on Windows and Linux.
const RGBA16F: usize = 115;
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`.
const READ_AND_DRAW: usize = 0x1 | 0x4;
/// `MTLStorageModePrivate`.
const GPU_ONLY: usize = 2;
const LOAD_DONT_CARE: usize = 0;
const LOAD_CLEAR: usize = 2;
const STORE: usize = 1;
/// `MTLPrimitiveTypeTriangle`.
const TRIANGLE: usize = 3;
/// `NSViewWidthSizable | NSViewHeightSizable`.
const SIZABLE: usize = 2 | 16;
/// `NSWindowBelow`.
const BELOW: isize = -1;
/// `NSWindowStyleMaskTitled`.
const TITLED: usize = 1;
/// `NSWindowOcclusionStateVisible`.
const SHOWN: usize = 1 << 1;

type Id = *mut c_void;
type Sel = *const c_void;

#[link(name = "objc")]
unsafe extern "C" {
   fn objc_getClass(name: *const c_char) -> Id;
   fn sel_registerName(name: *const c_char) -> Sel;
   fn objc_msgSend();
   fn objc_autoreleasePoolPush() -> *mut c_void;
   fn objc_autoreleasePoolPop(pool: *mut c_void);
}

unsafe extern "C" {
   #[link_name = "_dispatch_main_q"]
   static MAIN_QUEUE: u8;
   fn dispatch_async_f(queue: *const u8, context: *mut c_void, work: extern "C" fn(*mut c_void));
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
struct Point {
   x: f64,
   y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
struct Size {
   width:  f64,
   height: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
struct Rect {
   origin: Point,
   size:   Size,
}

/// `MTLRegion`.
#[repr(C)]
struct Region {
   origin: [usize; 3],
   size:   [usize; 3],
}

/// `MTLClearColor`.
#[repr(C)]
struct ClearColor {
   red:   f64,
   green: f64,
   blue:  f64,
   alpha: f64,
}

fn class(name: &CStr) -> Id {
   // SAFETY: a lookup by NUL-terminated name, nil when missing.
   unsafe { objc_getClass(name.as_ptr()) }
}

fn sel(name: &CStr) -> Sel {
   // SAFETY: registers or finds a selector by NUL-terminated name.
   unsafe { sel_registerName(name.as_ptr()) }
}

/// `objc_msgSend` cast to one method's exact signature, which arm64 needs
/// since it passes variadic arguments differently.
macro_rules! msg_send {
   ($name:ident ($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty) => {
      /// # Safety
      ///
      /// `object` is nil or responds to `selector` with this signature.
      unsafe fn $name(object: Id, selector: Sel $(, $arg: $ty)*) -> $ret {
         // SAFETY: the caller matches the method's signature.
         unsafe {
            let send: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
               std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            send(object, selector $(, $arg)*)
         }
      }
   };
}

msg_send!(send() -> Id);
msg_send!(send_id(arg: Id) -> Id);
msg_send!(send_unit() -> ());
msg_send!(send_set(arg: Id) -> ());
msg_send!(send_flag() -> bool);
msg_send!(send_is(arg: Id) -> bool);
msg_send!(send_set_flag(arg: bool) -> ());
msg_send!(send_count() -> usize);
msg_send!(send_int() -> isize);
msg_send!(send_at(at: usize) -> Id);
msg_send!(send_set_count(arg: usize) -> ());
msg_send!(send_float() -> f64);
msg_send!(send_set_float(arg: f64) -> ());
msg_send!(send_rect() -> Rect);
msg_send!(send_set_rect(arg: Rect) -> ());
msg_send!(send_set_size(arg: Size) -> ());
msg_send!(send_point() -> Point);
msg_send!(send_convert(point: Point, view: Id) -> Point);
msg_send!(send_place(view: Id, order: isize, relative: Id) -> ());
msg_send!(send_str(text: *const c_char) -> Id);
msg_send!(send_cstr() -> *const c_char);
msg_send!(send_compile(source: Id, options: Id, error: *mut Id) -> Id);
msg_send!(send_make(descriptor: Id, error: *mut Id) -> Id);
msg_send!(send_describe(format: usize, width: usize, height: usize, mipmapped: bool) -> Id);
msg_send!(send_upload(region: Region, level: usize, bytes: *const c_void, row: usize) -> ());
msg_send!(send_clear_color(color: ClearColor) -> ());
msg_send!(send_bytes(bytes: *const c_void, len: usize, at: usize) -> ());
msg_send!(send_texture(texture: Id, at: usize) -> ());
msg_send!(send_draw(kind: usize, start: usize, count: usize) -> ());

/// An Objective-C object this holds a reference to, released on drop.
struct Object(NonNull<c_void>);

// SAFETY: retain and release are atomic, and the objects that cross threads
// are Metal's, which any thread may use, and layers the render thread only
// asks for drawables.
unsafe impl Send for Object {}

impl Object {
   /// Takes the reference `id` came with, as `new`, `alloc` and `copy`
   /// methods give, or `None` for nil.
   fn owned(id: Id) -> Option<Self> {
      NonNull::new(id).map(Self)
   }

   /// Takes a reference of its own to `id`, or `None` for nil.
   ///
   /// # Safety
   ///
   /// `id` is nil or a live object.
   unsafe fn retained(id: Id) -> Option<Self> {
      let object = NonNull::new(id)?;
      // SAFETY: forwarded from the caller.
      unsafe { send(object.as_ptr(), sel(c"retain")) };
      Some(Self(object))
   }

   const fn id(&self) -> Id {
      self.0.as_ptr()
   }
}

impl Drop for Object {
   fn drop(&mut self) {
      // SAFETY: this holds one reference, given back once.
      unsafe { send_unit(self.id(), sel(c"release")) };
   }
}

/// An autorelease pool, drained on drop.
struct Pool(*mut c_void);

impl Pool {
   fn new() -> Self {
      // SAFETY: pushes a pool on this thread, popped by drop on it.
      Self(unsafe { objc_autoreleasePoolPush() })
   }
}

impl Drop for Pool {
   fn drop(&mut self) {
      // SAFETY: the pool `new` pushed on this thread, popped once.
      unsafe { objc_autoreleasePoolPop(self.0) };
   }
}

/// An autoreleased `NSString` of `text`, nil if it holds a NUL.
///
/// # Safety
///
/// Inside an autorelease pool.
unsafe fn ns_string(text: &str) -> Id {
   let Ok(text) = CString::new(text) else {
      return ptr::null_mut();
   };
   // SAFETY: `text` outlives the call, which copies it.
   unsafe {
      send_str(
         class(c"NSString"),
         sel(c"stringWithUTF8String:"),
         text.as_ptr(),
      )
   }
}

/// What an `NSError` says, the first line naming an error when it has
/// several, as Metal's compiler gives.
///
/// # Safety
///
/// `error` is nil or an `NSError`, inside an autorelease pool.
unsafe fn reason(error: Id) -> String {
   const LONGEST: usize = 300;
   if error.is_null() {
      return "no reason given".to_owned();
   }
   // SAFETY: an `NSError` describes itself as an `NSString`, whose UTF-8
   // lives as long as the pool.
   let text = unsafe {
      let text = send(error, sel(c"localizedDescription"));
      let utf8 = send_cstr(text, sel(c"UTF8String"));
      if utf8.is_null() {
         return "no reason given".to_owned();
      }
      CStr::from_ptr(utf8).to_string_lossy().into_owned()
   };
   let line = text
      .lines()
      .find(|line| line.contains("error"))
      .or_else(|| text.lines().find(|line| !line.trim().is_empty()))
      .unwrap_or_default()
      .trim();
   line.chars().take(LONGEST).collect()
}

/// Runs `work` on the main thread, where `AppKit` lives, through its
/// dispatch queue, and waits up to `wait` for what it gives.
fn on_main<T: Send + 'static>(
   wait: Duration,
   work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
   type Work = Box<dyn FnOnce() + Send>;
   extern "C" fn run(context: *mut c_void) {
      // SAFETY: `context` is the `Box<Work>` `on_main` leaked, read back
      // once.
      let work = unsafe { Box::from_raw(context.cast::<Work>()) };
      work();
   }
   let (tx, rx) = mpsc::sync_channel(1);
   let work: Box<Work> = Box::new(Box::new(move || {
      let _ = tx.send(work());
   }));
   // SAFETY: the main queue lives as long as the process, and `run` takes
   // back the box exactly once.
   unsafe { dispatch_async_f(&raw const MAIN_QUEUE, Box::into_raw(work).cast(), run) };
   rx.recv_timeout(wait).ok()
}

/// Whether the render thread runs.
static RUNNING: AtomicBool = AtomicBool::new(false);
/// Tells attached windows apart.
static NEXT_WINDOW: AtomicU64 = AtomicU64::new(1);

/// Starts drawing the current shader in every Discord window, unless it
/// already is. It stops on its own once no theme has a shader.
pub fn start() {
   if RUNNING.swap(true, Ordering::AcqRel) {
      return;
   }
   let spawned = std::thread::Builder::new()
      .name("sunbird-theme-metal".to_owned())
      .spawn(render);
   if let Err(err) = spawned {
      RUNNING.store(false, Ordering::Release);
      warn!("theme shader: starting the Metal thread: {err}");
   }
}

/// The render thread: draws until no theme has a shader, then gives the
/// windows back to GPUI.
fn render() {
   loop {
      {
         // What the renderer frees on its way out autoreleases into this.
         let _pool = Pool::new();
         Renderer::default().run();
      }
      let _ = on_main(MAIN_WAIT, detach_all);
      RUNNING.store(false, Ordering::Release);
      // A shader that came while this stopped found it running.
      if !active() || RUNNING.swap(true, Ordering::AcqRel) {
         return;
      }
   }
}

/// A Discord window the background draws in, kept on the main thread.
struct Attached {
   id:           u64,
   /// GPUI's view and the layer it draws into.
   gpui_view:    Object,
   gpui_layer:   Object,
   /// Sunbird's view, under GPUI's, and the layer it hosts.
   view:         Object,
   layer:        Object,
   /// Whether the background showed, so GPUI's layer stays transparent.
   see_through:  bool,
   /// Whether this made GPUI's layer transparent, so it goes back opaque.
   unset_opaque: bool,
   /// The drawable size last set, in pixels.
   size:         [u32; 2],
}

thread_local! {
   /// The windows the background draws in, on the main thread.
   static ATTACHED: RefCell<Vec<Attached>> = const { RefCell::new(Vec::new()) };
   /// The Metal device GPUI draws with, which Sunbird's layers use too.
   static DEVICE: RefCell<Option<Object>> = const { RefCell::new(None) };
}

/// What the main thread saw of a window, for one frame.
struct Seen {
   id:      u64,
   layer:   Object,
   size:    [u32; 2],
   scale:   f32,
   mouse:   [f32; 2],
   focused: bool,
   down:    bool,
}

/// What the main thread saw, for one frame.
struct Sample {
   device:   Option<Object>,
   /// Every attached window, shown or not.
   attached: Vec<u64>,
   windows:  Vec<Seen>,
}

/// Attaches to new windows, forgets closed ones, makes GPUI's layer
/// transparent where the background `shown` ids name showed, and reads
/// what the shader sees of each window that shows.
///
/// # Safety
///
/// On the main thread.
unsafe fn sample(shown: &[u64]) -> Sample {
   let _pool = Pool::new();
   let mut redraw = false;
   // SAFETY: on the main thread, inside a pool; every object is checked for
   // nil before it is messaged.
   let (ids, windows) = ATTACHED.with_borrow_mut(|attached| unsafe {
      attached.retain(|window| !send(window.view.id(), sel(c"window")).is_null());
      attach_new(attached);
      let mut seen = Vec::with_capacity(attached.len());
      for window in attached.iter_mut() {
         redraw |= sync_see_through(window, shown);
         seen.extend(look(window));
      }
      (attached.iter().map(|window| window.id).collect(), seen)
   });
   if redraw {
      crate::redraw();
   }
   Sample {
      // SAFETY: the device is a live object this thread holds.
      device: DEVICE.with_borrow(|device| unsafe {
         device
            .as_ref()
            .and_then(|device| Object::retained(device.id()))
      }),
      attached: ids,
      windows,
   }
}

/// Attaches to every visible titled or opaque window drawn by GPUI that
/// isn't yet.
///
/// # Safety
///
/// On the main thread, inside a pool.
unsafe fn attach_new(attached: &mut Vec<Attached>) {
   let metal_layer = class(c"CAMetalLayer");
   if metal_layer.is_null() {
      return;
   }
   // SAFETY: forwarded from the caller; every object is checked for nil
   // before it is messaged.
   unsafe {
      let app = send(class(c"NSApplication"), sel(c"sharedApplication"));
      let windows = send(app, sel(c"windows"));
      if windows.is_null() {
         return;
      }
      for at in 0..send_count(windows, sel(c"count")) {
         let window = send_at(windows, sel(c"objectAtIndex:"), at);
         let wanted = !window.is_null()
            && send_flag(window, sel(c"isVisible"))
            && (send_count(window, sel(c"styleMask")) & TITLED != 0
               || send_flag(window, sel(c"isOpaque")));
         let known = attached
            .iter()
            .any(|known| send(known.gpui_view.id(), sel(c"window")) == window);
         if !wanted || known {
            continue;
         }
         if let Some(gpui_view) = gpui_view(window, metal_layer)
            && let Some(window) = attach(gpui_view)
         {
            attached.push(window);
         }
      }
   }
}

/// The view of `window` GPUI draws into: its content view or one of its
/// subviews, backed by a `CAMetalLayer`.
///
/// # Safety
///
/// On the main thread, `window` a live `NSWindow`.
unsafe fn gpui_view(window: Id, metal_layer: Id) -> Option<Id> {
   // SAFETY: forwarded from the caller; nil is checked before messaging.
   unsafe {
      let content = send(window, sel(c"contentView"));
      if content.is_null() {
         return None;
      }
      let drawn_by_metal = |view: Id| {
         let layer = send(view, sel(c"layer"));
         !layer.is_null() && send_is(layer, sel(c"isKindOfClass:"), metal_layer)
      };
      if drawn_by_metal(content) {
         return Some(content);
      }
      let subviews = send(content, sel(c"subviews"));
      if subviews.is_null() {
         return None;
      }
      (0..send_count(subviews, sel(c"count")))
         .map(|at| send_at(subviews, sel(c"objectAtIndex:"), at))
         .find(|&view| !view.is_null() && drawn_by_metal(view))
   }
}

/// Puts a view hosting a `CAMetalLayer` of Sunbird's own under `gpui_view`.
///
/// # Safety
///
/// On the main thread, inside a pool, `gpui_view` a live view backed by a
/// `CAMetalLayer`.
unsafe fn attach(gpui_view: Id) -> Option<Attached> {
   // SAFETY: forwarded from the caller; every object made is checked for
   // nil before it is messaged.
   unsafe {
      let superview = send(gpui_view, sel(c"superview"));
      if superview.is_null() {
         return None;
      }
      let gpui_layer = Object::retained(send(gpui_view, sel(c"layer")))?;
      let gpui_view = Object::retained(gpui_view)?;
      let device = DEVICE.with_borrow_mut(|device| {
         if device.is_none() {
            *device = Object::retained(send(gpui_layer.id(), sel(c"device")));
         }
         device.as_ref().map(Object::id)
      })?;
      let layer = Object::owned(send(class(c"CAMetalLayer"), sel(c"new")))?;
      send_set(layer.id(), sel(c"setDevice:"), device);
      send_set_count(layer.id(), sel(c"setPixelFormat:"), BGRA8);
      send_set_flag(layer.id(), sel(c"setOpaque:"), true);
      let view = Object::owned(send(send(class(c"NSView"), sel(c"alloc")), sel(c"init")))?;
      // A layer set before `wantsLayer` makes the view host it, so AppKit
      // leaves its contents alone.
      send_set(view.id(), sel(c"setLayer:"), layer.id());
      send_set_flag(view.id(), sel(c"setWantsLayer:"), true);
      send_set_rect(
         view.id(),
         sel(c"setFrame:"),
         send_rect(gpui_view.id(), sel(c"frame")),
      );
      send_set_count(view.id(), sel(c"setAutoresizingMask:"), SIZABLE);
      send_place(
         superview,
         sel(c"addSubview:positioned:relativeTo:"),
         view.id(),
         BELOW,
         gpui_view.id(),
      );
      let id = NEXT_WINDOW.fetch_add(1, Ordering::Relaxed);
      info!("theme shader: drawing under Discord window {id} with Metal");
      Some(Attached {
         id,
         gpui_view,
         gpui_layer,
         view,
         layer,
         see_through: false,
         unset_opaque: false,
         size: [0, 0],
      })
   }
}

/// Makes GPUI's layer transparent once the background showed under it, and
/// again should GPUI make it opaque. Returns whether GPUI needs to draw again
/// for it to show.
///
/// # Safety
///
/// On the main thread.
unsafe fn sync_see_through(window: &mut Attached, shown: &[u64]) -> bool {
   window.see_through |= shown.contains(&window.id);
   // SAFETY: forwarded from the caller; the layer is live while held.
   unsafe {
      let layer = window.gpui_layer.id();
      if !window.see_through || !send_flag(layer, sel(c"isOpaque")) {
         return false;
      }
      send_set_flag(layer, sel(c"setOpaque:"), false);
   }
   window.unset_opaque = true;
   true
}

/// What the shader sees of `window`, or `None` while it doesn't show.
///
/// # Safety
///
/// On the main thread, inside a pool.
unsafe fn look(window: &mut Attached) -> Option<Seen> {
   // SAFETY: forwarded from the caller; the views are live while held, and
   // their window is checked for nil before it is messaged.
   unsafe {
      let ns_window = send(window.view.id(), sel(c"window"));
      if ns_window.is_null()
         || !send_flag(ns_window, sel(c"isVisible"))
         || send_count(ns_window, sel(c"occlusionState")) & SHOWN == 0
      {
         return None;
      }
      // GPUI's view follows its window; keep this one under it.
      let frame = send_rect(window.gpui_view.id(), sel(c"frame"));
      if send_rect(window.view.id(), sel(c"frame")) != frame {
         send_set_rect(window.view.id(), sel(c"setFrame:"), frame);
      }
      let scale = send_float(ns_window, sel(c"backingScaleFactor"));
      let size = [
         pixels(frame.size.width, scale),
         pixels(frame.size.height, scale),
      ];
      if size.contains(&0) {
         return None;
      }
      if size != window.size {
         let transaction = class(c"CATransaction");
         send_unit(transaction, sel(c"begin"));
         send_set_flag(transaction, sel(c"setDisableActions:"), true);
         send_set_float(window.layer.id(), sel(c"setContentsScale:"), scale);
         send_set_size(window.layer.id(), sel(c"setDrawableSize:"), Size {
            width:  f64::from(size[0]),
            height: f64::from(size[1]),
         });
         send_unit(transaction, sel(c"commit"));
         window.size = size;
      }
      // From the window's bottom left in points to the view's top left in
      // pixels, as `@builtin(position)` counts.
      let mouse = send_point(ns_window, sel(c"mouseLocationOutsideOfEventStream"));
      let mouse = send_convert(
         window.view.id(),
         sel(c"convertPoint:fromView:"),
         mouse,
         ptr::null_mut(),
      );
      let buttons = send_count(class(c"NSEvent"), sel(c"pressedMouseButtons"));
      Some(Seen {
         id: window.id,
         layer: Object::retained(window.layer.id())?,
         size,
         scale: narrow(scale),
         mouse: [
            narrow(mouse.x * scale),
            narrow((frame.size.height - mouse.y) * scale),
         ],
         focused: send_flag(ns_window, sel(c"isKeyWindow")),
         down: buttons & 1 != 0,
      })
   }
}

/// Gives every window back to GPUI: its layer opaque again where the
/// background made it transparent, and Sunbird's view gone.
fn detach_all() {
   let _pool = Pool::new();
   drop(DEVICE.take());
   let attached = ATTACHED.take();
   if attached.is_empty() {
      return;
   }
   for window in &attached {
      // SAFETY: on the main thread, which `on_main` runs this on; the
      // objects are live while held.
      unsafe {
         if window.unset_opaque {
            send_set_flag(window.gpui_layer.id(), sel(c"setOpaque:"), true);
         }
         send_unit(window.view.id(), sel(c"removeFromSuperview"));
      }
   }
   drop(attached);
   info!("theme shader: gave the windows back to GPUI");
   crate::redraw();
}

#[expect(
   clippy::cast_possible_truncation,
   clippy::cast_sign_loss,
   reason = "clamped to what Metal draws, so it fits"
)]
const fn pixels(points: f64, scale: f64) -> u32 {
   (points * scale).round().clamp(0.0, MAX_SIDE) as u32
}

#[expect(
   clippy::cast_possible_truncation,
   reason = "window coordinates and scales are far within f32"
)]
const fn narrow(value: f64) -> f32 {
   value as f32
}

#[expect(
   clippy::cast_precision_loss,
   reason = "sizes and frame counts past 2^24 only lose precision"
)]
const fn float(value: u32) -> f32 {
   value as f32
}

/// What the render thread keeps between frames.
#[derive(Default)]
struct Renderer {
   device:  Option<Object>,
   queue:   Option<Object>,
   /// The pipelines of the current shader.
   built:   Option<Built>,
   /// The buffer each window's `state` pass draws into.
   buffers: Vec<Buffer>,
   /// The command buffers a shader drew with that may not have finished,
   /// with its generation, to see whether the GPU gave up on one. A queue
   /// keeps at most 64 unfinished (past that `commandBuffer` waits), and
   /// finished ones go every frame, so this stays small without a cap.
   sent:    Vec<(u64, Object)>,
   /// Frames in a row each window missed, by its id, with the generation of
   /// the shader they were missed for.
   misses:  HashMap<u64, (u64, u32)>,
}

/// The pipelines and picture of one shader.
struct Built {
   generation: u64,
   main:       Object,
   state:      Option<Object>,
   picture:    Option<Object>,
}

/// The two textures a window's `state` pass takes turns drawing into, one
/// read while the other is drawn.
struct Buffer {
   window:     u64,
   generation: u64,
   size:       [u32; 2],
   textures:   [Object; 2],
   next:       usize,
   frame:      u32,
   fresh:      bool,
}

/// One frame's turn of a [`Buffer`].
struct Turn {
   /// What the `state` pass draws into this frame, and the main pass reads.
   current:  Id,
   /// What it drew the frame before.
   previous: Id,
   frame:    u32,
   /// Made this frame, so what it held before is garbage.
   fresh:    bool,
}

impl Buffer {
   const fn turn(&mut self) -> Turn {
      let at = self.next;
      let turn = Turn {
         current:  self.textures[at].id(),
         previous: self.textures[1 - at].id(),
         frame:    self.frame,
         fresh:    self.fresh,
      };
      self.next = 1 - at;
      self.frame = self.frame.saturating_add(1);
      self.fresh = false;
      turn
   }
}

impl Renderer {
   /// Draws until no theme has a shader.
   fn run(&mut self) {
      let mut shown = Vec::new();
      loop {
         let _pool = Pool::new();
         let started = Instant::now();
         let Some(job) = job().filter(|_| active()) else {
            return;
         };
         if let Some(code) = self.stopped(job.generation) {
            if GAVE_UP.contains(&code) {
               warn!("theme shader: Metal stopped a frame with error {code}");
               hung(job.generation);
            } else if matches!(job.program, Program::Ready(_)) {
               fail(
                  job.generation,
                  &format!("Metal stopped a frame with error {code}"),
               );
            }
            continue;
         }
         let request = std::mem::take(&mut shown);
         // SAFETY: `on_main` runs it on the main thread.
         let Some(seen) = on_main(MAIN_WAIT, move || unsafe { sample(&request) }) else {
            continue;
         };
         if seen.windows.is_empty() {
            std::thread::sleep(IDLE);
            continue;
         }
         if !self.use_device(seen.device) {
            return;
         }
         // Covered windows keep their buffer and misses.
         self
            .buffers
            .retain(|buffer| seen.attached.contains(&buffer.window));
         self
            .misses
            .retain(|window, _| seen.attached.contains(window));
         for window in &seen.windows {
            let err = match self.draw(window, &job) {
               Ok(true) => {
                  self.misses.remove(&window.id);
                  shown.push(window.id);
                  crate::background::owns_clear();
                  continue;
               },
               // `nextDrawable` gives nil now and then (it times out after a
               // second), so only a run of them counts.
               Ok(false) => "Metal gave no drawable".to_owned(),
               // The plain background draws from the next frame on.
               Err(err) if matches!(job.program, Program::Ready(_)) => {
                  fail(job.generation, &err);
                  break;
               },
               Err(err) => err,
            };
            // A run of misses counts for one shader: a theme switched to
            // starts its own.
            let missed = self.misses.entry(window.id).or_insert((job.generation, 0));
            if missed.0 != job.generation {
               *missed = (job.generation, 0);
            }
            missed.1 += 1;
            if missed.1 >= MISSES {
               if cannot_draw_for(job.generation, "Metal can't draw the background.") {
                  warn!("theme shader: {err}");
                  return;
               }
               // The theme changed during the last miss.
               self.misses.remove(&window.id);
            }
         }
         if let Some(rest) = FRAME.checked_sub(started.elapsed()) {
            std::thread::sleep(rest);
         }
      }
   }

   /// The error code Metal stopped a frame of `generation`'s shader with, one
   /// in [`GAVE_UP`] first, as the GPU gives on one that runs too long.
   /// Forgets the frames that finished. The others stay watched after an
   /// ordinary error, while the plain background draws, so the GPU giving up
   /// on one later is still seen; once it did, that shader's are forgotten,
   /// so it is told once.
   fn stopped(&mut self, generation: u64) -> Option<isize> {
      /// `MTLCommandBufferStatusCompleted` and `MTLCommandBufferStatusError`.
      const COMPLETED: usize = 4;
      const ERROR: usize = 5;
      let mut stopped = None::<isize>;
      self.sent.retain(|(sent, cmd)| {
         // SAFETY: a command buffer this holds, whose status and error any
         // thread may read; the error is nil or an `NSError`, autoreleased
         // into the frame's pool.
         unsafe {
            let status = send_count(cmd.id(), sel(c"status"));
            if status == ERROR
               && *sent == generation
               && stopped.is_none_or(|code| !GAVE_UP.contains(&code))
            {
               stopped = Some(send_int(send(cmd.id(), sel(c"error")), sel(c"code")));
            }
            status < COMPLETED
         }
      });
      if stopped.is_some_and(|code| GAVE_UP.contains(&code)) {
         self.sent.retain(|(sent, _)| *sent != generation);
      }
      stopped
   }

   /// Draws with `device`, starting over when it changed. Returns false when
   /// Metal can't draw here.
   fn use_device(&mut self, device: Option<Object>) -> bool {
      let Some(device) = device else {
         return true;
      };
      if self
         .device
         .as_ref()
         .is_some_and(|known| known.id() == device.id())
      {
         return true;
      }
      *self = Self::default();
      // SAFETY: a live `MTLDevice`, which makes queues from any thread.
      let queue = unsafe { send(device.id(), sel(c"newCommandQueue")) };
      let Some(queue) = Object::owned(queue) else {
         cannot_draw("Metal gave Sunbird no command queue.");
         return false;
      };
      self.device = Some(device);
      self.queue = Some(queue);
      true
   }

   /// Draws `job` into the next drawable of `window`'s layer. Returns
   /// whether it presented one.
   fn draw(&mut self, window: &Seen, job: &Job) -> Result<bool, String> {
      let Some(queue) = self.queue.as_ref().map(Object::id) else {
         return Ok(false);
      };
      // SAFETY: the layer is a live `CAMetalLayer`, whose drawables any
      // thread may take; what Metal gives is autoreleased into the frame's
      // pool, checked for nil before it is messaged, and retained to be kept
      // past it.
      unsafe {
         let drawable = send(window.layer.id(), sel(c"nextDrawable"));
         if drawable.is_null() {
            return Ok(false);
         }
         let target = send(drawable, sel(c"texture"));
         let cmd = send(queue, sel(c"commandBuffer"));
         if target.is_null() || cmd.is_null() {
            return Err("Metal gave no command buffer".to_owned());
         }
         match &job.program {
            Program::Ready(shader) => self.shade(cmd, target, window, job, shader)?,
            Program::Pending | Program::Failed => clear(cmd, target, job.fallback)?,
         }
         send_set(cmd, sel(c"presentDrawable:"), drawable);
         send_unit(cmd, sel(c"commit"));
         if matches!(job.program, Program::Ready(_))
            && let Some(cmd) = Object::retained(cmd)
         {
            self.sent.push((job.generation, cmd));
         }
      }
      Ok(true)
   }

   /// Encodes `shader` drawing `window` into `target`, through its buffer
   /// when it has a `state` pass.
   ///
   /// # Safety
   ///
   /// `cmd` is a command buffer of this renderer's queue, not yet committed,
   /// and `target` a texture it may draw into.
   unsafe fn shade(
      &mut self,
      cmd: Id,
      target: Id,
      window: &Seen,
      job: &Job,
      shader: &Bytecode,
   ) -> Result<(), String> {
      let (main, state, picture) = self.build(job.generation, shader)?;
      let mut uniforms = Uniforms {
         resolution: [float(window.size[0]), float(window.size[1])],
         mouse: window.mouse,
         time: job.time,
         scale: window.scale,
         focused: f32::from(u8::from(window.focused)),
         mouse_down: f32::from(u8::from(window.down)),
         discord: events::signals(),
         date: clock::date(),
         param: crate::params::block(),
         ..Uniforms::default()
      };
      let buffer = if let Some(state) = state {
         let size = buffer_size(shader.resolution, window.size.into());
         let turn = self.buffer(window.id, job.generation, size)?.turn();
         // At a `@resolution` below 100%, the shader draws a smaller buffer
         // and sees a smaller window.
         uniforms = uniforms.shrunk(shader.resolution, size);
         uniforms.frame = float(turn.frame);
         // SAFETY: forwarded from the caller; the buffer's textures live
         // while the command buffer, which retains them, runs.
         unsafe {
            if turn.fresh {
               clear(cmd, turn.previous, [0.0; 4])?;
            }
            pass(
               cmd,
               turn.current,
               Some(buffer_blank(shader.resolution, job.fallback)),
               state,
               &uniforms,
               Some(turn.previous),
               picture,
            )?;
         }
         Some(turn.current)
      } else {
         None
      };
      // SAFETY: forwarded from the caller.
      unsafe {
         pass(
            cmd,
            target,
            Some(job.fallback),
            main,
            &uniforms,
            buffer,
            picture,
         )
      }
   }

   /// The main and `state` pipelines and the picture of the shader of
   /// `generation`, built from `shader` the first time.
   fn build(
      &mut self,
      generation: u64,
      shader: &Bytecode,
   ) -> Result<(Id, Option<Id>, Option<Id>), String> {
      let Some(device) = self.device.as_ref().map(Object::id) else {
         return Err("no Metal device".to_owned());
      };
      if self
         .built
         .as_ref()
         .is_none_or(|built| built.generation != generation)
      {
         self.built = None;
         self.buffers.clear();
         // SAFETY: a live `MTLDevice`, which builds from any thread.
         let built = unsafe { make(device, generation, shader) }?;
         info!("theme shader: built the Metal pipelines");
         self.built = Some(built);
      }
      let built = self.built.as_ref().ok_or("no Metal pipelines")?;
      Ok((
         built.main.id(),
         built.state.as_ref().map(Object::id),
         built.picture.as_ref().map(Object::id),
      ))
   }

   /// The buffer of `window` for the shader of `generation`, made anew when
   /// it has none or its size changed.
   fn buffer(
      &mut self,
      window: u64,
      generation: u64,
      size: (u32, u32),
   ) -> Result<&mut Buffer, String> {
      let size: [u32; 2] = size.into();
      if let Some(at) = self
         .buffers
         .iter()
         .position(|buffer| buffer.window == window)
      {
         if self.buffers[at].generation == generation && self.buffers[at].size == size {
            return Ok(&mut self.buffers[at]);
         }
         self.buffers.swap_remove(at);
      }
      let device = self
         .device
         .as_ref()
         .map(Object::id)
         .ok_or("no Metal device")?;
      // SAFETY: a live `MTLDevice`, which makes textures from any thread.
      let make = || unsafe { texture(device, RGBA16F, size, true) };
      let buffer = Buffer {
         window,
         generation,
         size,
         textures: [make()?, make()?],
         next: 0,
         frame: 0,
         fresh: true,
      };
      info!(
         "theme shader: made the {}x{} buffer the state pass draws into",
         size[0],
         size[1]
      );
      self.buffers.push(buffer);
      self
         .buffers
         .last_mut()
         .ok_or_else(|| "no buffer".to_owned())
   }
}

/// Compiles `shader` and builds its pipelines, and uploads its picture.
///
/// # Safety
///
/// `device` is a live `MTLDevice`, inside an autorelease pool.
unsafe fn make(device: Id, generation: u64, shader: &Bytecode) -> Result<Built, String> {
   // SAFETY: forwarded from the caller; what Metal makes is checked for nil
   // before it is messaged.
   unsafe {
      let mut error = ptr::null_mut();
      let library = send_compile(
         device,
         sel(c"newLibraryWithSource:options:error:"),
         ns_string(&shader.source),
         ptr::null_mut(),
         &raw mut error,
      );
      let library =
         Object::owned(library).ok_or_else(|| format!("compiling for Metal: {}", reason(error)))?;
      let function = |name: &str| {
         let function = send_id(library.id(), sel(c"newFunctionWithName:"), ns_string(name));
         Object::owned(function).ok_or_else(|| format!("Metal compiled no {name}"))
      };
      let vertex = function(&shader.vertex_entry)?;
      let main = pipeline(device, &vertex, &function(&shader.fragment_entry)?, BGRA8)?;
      let state = shader
         .state_entry
         .as_deref()
         .map(|entry| pipeline(device, &vertex, &function(entry)?, RGBA16F))
         .transpose()?;
      let picture = shader
         .image
         .as_ref()
         .map(|picture| upload(device, picture))
         .transpose()?;
      Ok(Built {
         generation,
         main,
         state,
         picture,
      })
   }
}

/// A pipeline drawing the fullscreen triangle with `fragment` into a
/// texture of `format`.
///
/// # Safety
///
/// `device` made `vertex` and `fragment`, inside an autorelease pool.
unsafe fn pipeline(
   device: Id,
   vertex: &Object,
   fragment: &Object,
   format: usize,
) -> Result<Object, String> {
   // SAFETY: forwarded from the caller; what Metal makes is checked for nil
   // before it is messaged.
   unsafe {
      let descriptor = send(class(c"MTLRenderPipelineDescriptor"), sel(c"alloc"));
      let descriptor = Object::owned(send(descriptor, sel(c"init")))
         .ok_or("Metal gave no pipeline descriptor")?;
      send_set(descriptor.id(), sel(c"setVertexFunction:"), vertex.id());
      send_set(descriptor.id(), sel(c"setFragmentFunction:"), fragment.id());
      let colors = send(descriptor.id(), sel(c"colorAttachments"));
      let color = send_at(colors, sel(c"objectAtIndexedSubscript:"), 0);
      if color.is_null() {
         return Err("Metal gave no pipeline color attachment".to_owned());
      }
      send_set_count(color, sel(c"setPixelFormat:"), format);
      let mut error = ptr::null_mut();
      let pipeline = send_make(
         device,
         sel(c"newRenderPipelineStateWithDescriptor:error:"),
         descriptor.id(),
         &raw mut error,
      );
      Object::owned(pipeline).ok_or_else(|| format!("making the Metal pipeline: {}", reason(error)))
   }
}

/// A 2D texture of `format` and `size`, one the GPU alone draws into and
/// reads for `drawn`, or one the CPU fills otherwise.
///
/// # Safety
///
/// `device` is a live `MTLDevice`, inside an autorelease pool.
unsafe fn texture(
   device: Id,
   format: usize,
   size: [u32; 2],
   drawn: bool,
) -> Result<Object, String> {
   // SAFETY: forwarded from the caller; the descriptor is checked for nil
   // before it is messaged.
   unsafe {
      let descriptor = send_describe(
         class(c"MTLTextureDescriptor"),
         sel(c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
         format,
         size[0] as usize,
         size[1] as usize,
         false,
      );
      if descriptor.is_null() {
         return Err("Metal gave no texture descriptor".to_owned());
      }
      if drawn {
         send_set_count(descriptor, sel(c"setUsage:"), READ_AND_DRAW);
         send_set_count(descriptor, sel(c"setStorageMode:"), GPU_ONLY);
      }
      let texture = send_id(device, sel(c"newTextureWithDescriptor:"), descriptor);
      Object::owned(texture).ok_or_else(|| format!("Metal made no {}x{} texture", size[0], size[1]))
   }
}

/// The picture as a texture.
///
/// # Safety
///
/// `device` is a live `MTLDevice`, inside an autorelease pool.
unsafe fn upload(device: Id, picture: &Picture) -> Result<Object, String> {
   let (width, height) = (picture.width as usize, picture.height as usize);
   if picture.rgba.len() < width.saturating_mul(height).saturating_mul(4) {
      return Err("the picture holds fewer pixels than it says".to_owned());
   }
   // SAFETY: forwarded from the caller; the texture is as large as the
   // region, and the pixels as many as it reads.
   unsafe {
      let texture = texture(device, RGBA8, [picture.width, picture.height], false)?;
      send_upload(
         texture.id(),
         sel(c"replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
         Region {
            origin: [0; 3],
            size:   [width, height, 1],
         },
         0,
         picture.rgba.as_ptr().cast(),
         width * 4,
      );
      Ok(texture)
   }
}

/// Starts a render pass drawing into `into`, cleared to `color` first when
/// given, and returns its encoder.
///
/// # Safety
///
/// `cmd` is a command buffer not yet committed, and `into` a texture it may
/// draw into, inside an autorelease pool.
unsafe fn begin(cmd: Id, into: Id, color: Option<[f32; 4]>) -> Result<Id, String> {
   // SAFETY: forwarded from the caller; what Metal gives is checked for nil
   // before it is messaged.
   unsafe {
      let descriptor = send(
         class(c"MTLRenderPassDescriptor"),
         sel(c"renderPassDescriptor"),
      );
      let colors = send(descriptor, sel(c"colorAttachments"));
      let attachment = send_at(colors, sel(c"objectAtIndexedSubscript:"), 0);
      if attachment.is_null() {
         return Err("Metal gave no render pass".to_owned());
      }
      send_set(attachment, sel(c"setTexture:"), into);
      if let Some([red, green, blue, alpha]) = color {
         send_set_count(attachment, sel(c"setLoadAction:"), LOAD_CLEAR);
         send_clear_color(attachment, sel(c"setClearColor:"), ClearColor {
            red:   f64::from(red),
            green: f64::from(green),
            blue:  f64::from(blue),
            alpha: f64::from(alpha),
         });
      } else {
         send_set_count(attachment, sel(c"setLoadAction:"), LOAD_DONT_CARE);
      }
      send_set_count(attachment, sel(c"setStoreAction:"), STORE);
      let encoder = send_id(cmd, sel(c"renderCommandEncoderWithDescriptor:"), descriptor);
      if encoder.is_null() {
         return Err("Metal gave no render encoder".to_owned());
      }
      Ok(encoder)
   }
}

/// Fills `into` with `color`.
///
/// # Safety
///
/// As [`begin`].
unsafe fn clear(cmd: Id, into: Id, color: [f32; 4]) -> Result<(), String> {
   // SAFETY: forwarded from the caller.
   unsafe {
      let encoder = begin(cmd, into, Some(color))?;
      send_unit(encoder, sel(c"endEncoding"));
   }
   Ok(())
}

/// Draws the fullscreen triangle into `into` with `pipeline`, reading
/// `uniforms` as `sunbird` and the buffer and picture when given. `clear`
/// is what the pass starts from, `None` when the triangle covers it all.
///
/// # Safety
///
/// As [`begin`], `pipeline` made by the queue's device for `into`'s format,
/// and the textures that device's.
unsafe fn pass(
   cmd: Id,
   into: Id,
   clear: Option<[f32; 4]>,
   pipeline: Id,
   uniforms: &Uniforms,
   buffer: Option<Id>,
   picture: Option<Id>,
) -> Result<(), String> {
   // SAFETY: forwarded from the caller; Metal copies the uniforms before
   // the call returns.
   unsafe {
      let encoder = begin(cmd, into, clear)?;
      send_set(encoder, sel(c"setRenderPipelineState:"), pipeline);
      send_bytes(
         encoder,
         sel(c"setFragmentBytes:length:atIndex:"),
         ptr::from_ref(uniforms).cast(),
         size_of::<Uniforms>(),
         usize::from(MSL_SUNBIRD),
      );
      let textures = [(buffer, MSL_BUFFER), (picture, MSL_IMAGE)];
      for (texture, slot) in textures {
         if let Some(texture) = texture {
            send_texture(
               encoder,
               sel(c"setFragmentTexture:atIndex:"),
               texture,
               usize::from(slot),
            );
         }
      }
      send_draw(
         encoder,
         sel(c"drawPrimitives:vertexStart:vertexCount:"),
         TRIANGLE,
         0,
         3,
      );
      send_unit(encoder, sel(c"endEncoding"));
   }
   Ok(())
}
