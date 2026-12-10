//! The theme's background shader and what draws it inside GPUI's frames.
//!
//! On Windows and Linux the shader draws at the window clear. Metal draws in a
//! layer below GPUI on Apple silicon. Compilation and theme reads stay off the
//! render thread.

#[cfg(any(windows, target_os = "linux"))]
use std::cell::Cell;
#[cfg(windows)]
use std::sync::{
   OnceLock,
   atomic::AtomicUsize,
};
use std::{
   path::PathBuf,
   sync::{
      Arc,
      Mutex,
      PoisonError,
      atomic::{
         AtomicBool,
         AtomicU64,
         Ordering,
      },
   },
   time::Instant,
};

#[cfg(any(windows, target_os = "linux"))] use crate::audio;
#[cfg(target_os = "macos")] use crate::metal;
#[cfg(target_os = "linux")]
use crate::{
   blur,
   vulkan,
};
use crate::{
   css::{
      Backdrop,
      Placed,
      ShaderSource,
   },
   events,
   picture::{
      self,
      Picture,
   },
   shader::{
      self,
      Bytecode,
   },
};
#[cfg(windows)]
use crate::{
   d3d11,
   locate::DirectxClear,
   window,
};

/// What the clear hook draws for the current theme.
#[derive(Clone)]
pub enum Program {
   /// Still compiling: keep the clear opaque.
   Pending,
   Ready(Arc<Bytecode>),
   /// Logged once: keep the clear opaque.
   Failed,
}

struct Shared {
   /// Bumped on every new source so a slow compile can't publish over a
   /// newer theme, and so the render thread rebuilds its pipeline.
   generation: u64,
   source:     Option<ShaderSource>,
   /// The percent of the window's size the shader draws at.
   resolution: u8,
   /// What the theme's `@image` names.
   image:      Option<String>,
   /// What its named `@image` tags name.
   images:     Vec<(String, String)>,
   program:    Program,
   fallback:   [f32; 4],
   started:    Instant,
}

static SHARED: Mutex<Option<Shared>> = Mutex::new(None);
/// Whether this library runs: between `start` and `stop`.
static RUNNING: AtomicBool = AtomicBool::new(false);
/// Bumped by each `start`, so draw depths counted under an earlier start
/// don't carry over.
#[cfg(any(windows, target_os = "linux"))]
static STARTS: AtomicU64 = AtomicU64::new(0);
/// Whether a theme declares a background shader, so draws are armed to
/// make the window's clear opaque.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Why backgrounds can't draw on this Discord, once known.
static UNDRAWABLE: Mutex<Option<String>> = Mutex::new(None);
/// The last generation turned off, so each shader is told about once.
static TURNED_OFF: AtomicU64 = AtomicU64::new(0);
/// Whether that shader compiled and draws, so it needs frames of its own.
/// Only changed under the `SHARED` lock.
static READY: AtomicBool = AtomicBool::new(false);
/// Whether that theme asks for `@backdrop blur`.
static BLUR: AtomicBool = AtomicBool::new(false);
/// What the renderer draw needs, located once per process.
#[cfg(windows)]
static FOUND: OnceLock<DirectxClear> = OnceLock::new();
/// Sunbird's themes folder, for `@image` files.
static THEMES: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Whether Sunbird was told this library draws behind the window since it
/// last stopped.
static SAID_DRAWING: AtomicBool = AtomicBool::new(false);

/// Called where a draw took over the window's clear, which an armed draw
/// makes opaque even before its shader compiles: tells Sunbird once, so a
/// shader theme's surfaces can be translucent.
pub fn owns_clear() {
   if !SAID_DRAWING.swap(true, Ordering::AcqRel) {
      crate::backdrop(true, None);
   }
}

/// Tells Sunbird the window's clear is GPUI's again, transparent, and why.
fn gave_up_clear(reason: Option<&str>) {
   SAID_DRAWING.store(false, Ordering::Release);
   crate::backdrop(false, reason);
}

/// Keeps a locator finishing on another thread from starting a watcher after
/// unload.
#[cfg(windows)]
static FOLLOW: Mutex<()> = Mutex::new(());

/// One frame's worth of what the clear hook needs.
pub struct Job {
   pub generation: u64,
   pub program:    Program,
   pub fallback:   [f32; 4],
   pub time:       f32,
}

/// Starts drawing: reads what Sunbird located, registers the draw callback
/// and follows the active theme.
pub fn start() {
   stop();
   #[cfg(any(windows, target_os = "linux"))]
   STARTS.fetch_add(1, Ordering::AcqRel);
   *UNDRAWABLE.lock().unwrap_or_else(PoisonError::into_inner) = None;
   TURNED_OFF.store(0, Ordering::Release);
   // A Sunbird that reloads the plugin without unloading this library left
   // an earlier start's hooks in, which would refuse the same hooks again.
   #[cfg(any(windows, target_os = "linux"))]
   crate::unhook_all();
   #[cfg(windows)]
   d3d11::forget_hooks();
   #[cfg(any(windows, target_os = "linux"))]
   audio::forget_hooks();
   SAID_DRAWING.store(false, Ordering::Release);
   RUNNING.store(true, Ordering::SeqCst);
   let Some(home) = crate::query("home").map(PathBuf::from) else {
      warn!("theme shader: Sunbird gave no home folder, so no theme is read");
      return;
   };
   *THEMES.lock().unwrap_or_else(PoisonError::into_inner) = Some(crate::theme::themes_dir(&home));
   #[cfg(any(windows, target_os = "linux"))]
   if crate::query("draw-hooked").as_deref() != Some("true") {
      cannot_draw("Sunbird didn't hook how this Discord build draws its window.");
      crate::theme::start(home);
      return;
   }
   #[cfg(windows)]
   locate_on_worker(home);
   #[cfg(target_os = "linux")]
   {
      if !crate::observe_draw(Some(crate::draw_callback)) {
         cannot_draw("Sunbird refused the draw callback.");
      }
      crate::theme::start(home);
   }
   #[cfg(target_os = "macos")]
   crate::theme::start(home);
}

#[cfg(windows)]
fn locate_on_worker(home: PathBuf) {
   let start = STARTS.load(Ordering::Acquire);
   // Locating can index Discord's code first, which takes a while, and the
   // theme is read once it is done, so the first one read can draw.
   let spawned = std::thread::Builder::new()
      .name("sunbird-theme-locate".to_owned())
      .spawn(move || crate::guard((), || locate_then_follow(home, start)));
   if let Err(err) = spawned {
      warn!("theme shader: starting the locator thread: {err}");
   }
}

/// Locates what drawing needs, once per process, then observes draws and
/// follows the theme, unless start `start` was stopped meanwhile.
#[cfg(windows)]
fn locate_then_follow(home: PathBuf, start: u64) {
   let located = FOUND.get().is_none().then(crate::locate::found);
   let _follow = FOLLOW.lock().unwrap_or_else(PoisonError::into_inner);
   if !running() || STARTS.load(Ordering::Acquire) != start {
      return;
   }
   if let Some(located) = located {
      match located {
         Ok(found) => {
            let _ = FOUND.set(found);
         },
         Err(err) => {
            warn!("theme shader: {err}");
            cannot_draw("Sunbird can't find how this Discord build draws its window.");
         },
      }
   }
   if FOUND.get().is_some() && !crate::observe_draw(Some(crate::draw_callback)) {
      cannot_draw("Sunbird refused the draw callback.");
   }
   crate::theme::start(home);
}

/// Stops the watcher and releases the resources held for its last theme.
pub fn stop() {
   #[cfg(windows)]
   let _follow = FOLLOW.lock().unwrap_or_else(PoisonError::into_inner);
   // SeqCst with `DRAWING`: see the clear detour.
   if !RUNNING.swap(false, Ordering::SeqCst) {
      return;
   }
   #[cfg(any(windows, target_os = "linux"))]
   crate::observe_draw(None);
   crate::theme::stop();
   set(None, 100, None, &[], [0.0, 0.0, 0.0, 1.0], Backdrop::Clear);
   #[cfg(any(windows, target_os = "linux"))]
   crate::keep_frames(false);
   gave_up_clear(None);
   #[cfg(windows)]
   {
      d3d11::release_after_draws();
      window::unblur_all();
   }
   #[cfg(target_os = "linux")]
   {
      audio::finish_install();
      blur::sync(None, false);
      vulkan::drop_pipeline();
   }
   crate::redraw();
}

/// Whether this library runs, for detours Sunbird hasn't taken off yet.
#[cfg(any(windows, target_os = "linux"))]
pub fn running() -> bool {
   RUNNING.load(Ordering::SeqCst)
}

/// Says why backgrounds can't draw on this Discord. Where a theme with a
/// shader leaves the window clear it would show what is behind it, so that
/// shader stops.
pub fn cannot_draw(reason: &str) {
   let first = {
      let mut undrawable = UNDRAWABLE.lock().unwrap_or_else(PoisonError::into_inner);
      let first = undrawable.is_none();
      if first {
         *undrawable = Some(reason.to_owned());
      }
      first
   };
   if first {
      warn!("theme shader: backgrounds can't draw here: {reason}");
   }
   turn_off_because(None, reason);
}

/// Whether Metal should keep its layers attached.
#[cfg(target_os = "macos")]
pub fn active() -> bool {
   ACTIVE.load(Ordering::Acquire)
}

#[cfg(target_os = "macos")]
pub fn cannot_draw_for(generation: u64, reason: &str) -> bool {
   let shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
   if shared
      .as_ref()
      .is_none_or(|current| current.generation != generation)
   {
      return false;
   }
   let mut undrawable = UNDRAWABLE.lock().unwrap_or_else(PoisonError::into_inner);
   undrawable.get_or_insert_with(|| reason.to_owned());
   drop(undrawable);
   drop(shared);
   turn_off_because(Some(generation), reason);
   true
}

/// Stops the shader of `generation` after the GPU gave up on it.
#[cfg(any(windows, target_os = "macos"))]
pub fn hung(generation: u64) {
   publish(generation, Program::Failed);
   turn_off_because(
      Some(generation),
      "It made the GPU stop responding. Edit or change the theme to try again.",
   );
}

fn undrawable() -> bool {
   UNDRAWABLE
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .is_some()
}

/// Stops drawing the current shader, when of `only`, and logs why once per
/// shader. Sunbird turned the theme off here; a library can't, so the shader
/// stays off until the theme changes.
fn turn_off_because(only: Option<u64>, reason: &str) {
   let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
   let Some(current) = shared
      .as_mut()
      .filter(|s| s.source.is_some() && only.is_none_or(|only| only == s.generation))
   else {
      return;
   };
   let generation = current.generation;
   current.program = Program::Failed;
   READY.store(false, Ordering::Release);
   listen(None);
   // Where the clear can still be made opaque it stays so, for tokens that
   // count on a background behind them.
   if undrawable() {
      ACTIVE.store(false, Ordering::Release);
      gave_up_clear(Some(reason));
   }
   let claimed = TURNED_OFF.swap(generation, Ordering::AcqRel) != generation;
   drop(shared);
   changed();
   if claimed {
      warn!("theme shader: the background shader stopped drawing. {reason}");
   }
}

/// Shows `source` behind Discord, or nothing for `None`, drawn at
/// `resolution` percent of the window's size and reading the picture
/// `image` names and the named `images`. `fallback` is the opaque clear
/// used while it compiles or when it fails, and `backdrop` what shows where
/// it is transparent.
pub fn set(
   source: Option<&ShaderSource>,
   resolution: u8,
   image: Option<&str>,
   images: &[(String, String)],
   fallback: [f32; 4],
   backdrop: Backdrop,
) {
   let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
   BLUR.store(backdrop == Backdrop::Blur, Ordering::Release);
   if let Some(current) = shared.as_mut()
      && current.source.as_ref() == source
      && current.resolution == resolution
      && current.image.as_deref() == image
      && current.images == images
   {
      current.fallback = fallback;
      // Applied again, a drawing shader retries inputs that failed to
      // start, such as the audio hooks.
      if matches!(current.program, Program::Ready(_)) {
         listen(current.source.as_ref());
      }
      return;
   }
   let generation = shared.as_ref().map_or(1, |s| s.generation + 1);
   *shared = Some(Shared {
      generation,
      source: source.cloned(),
      resolution,
      image: image.map(str::to_owned),
      images: images.to_vec(),
      program: Program::Pending,
      fallback,
      started: Instant::now(),
   });
   READY.store(false, Ordering::Release);
   let active = source.is_some() && drawable();
   ACTIVE.store(active, Ordering::Release);
   // Until it compiles.
   listen(None);
   drop(shared);
   changed();
   if source.is_some() && undrawable() {
      let reason = UNDRAWABLE
         .lock()
         .unwrap_or_else(PoisonError::into_inner)
         .clone()
         .unwrap_or_default();
      turn_off_because(None, &reason);
   }
   let mut queue = QUEUE.lock().unwrap_or_else(PoisonError::into_inner);
   if queue
      .next
      .as_ref()
      .is_some_and(|next| next.generation > generation)
   {
      return;
   }
   let Some(source) = source.filter(|_| active).cloned() else {
      // A build still waiting would only be dropped once done.
      queue.next = None;
      return;
   };
   queue.next = Some(Request {
      generation,
      source,
      resolution,
      image: image.map(str::to_owned),
      images: images.to_vec(),
   });
   if queue.running {
      return;
   }
   queue.running = true;
   drop(queue);
   // naga recurses once for each declaration another one waits on, which a
   // 64 KB shader can chain thousands deep, and a stack overflow ends
   // Discord. Only the pages the thread touches are committed.
   let spawned = std::thread::Builder::new()
      .name("sunbird-theme-shader".to_owned())
      .stack_size(64 << 20)
      .spawn(|| crate::guard((), compile_queued));
   if let Err(err) = spawned {
      warn!("theme shader: starting the compiler thread: {err}");
      let mut queue = QUEUE.lock().unwrap_or_else(PoisonError::into_inner);
      queue.running = false;
      let waiting = queue.next.take();
      drop(queue);
      if let Some(request) = waiting {
         publish(request.generation, Program::Failed);
      }
   }
}

/// A shader for the compiler thread to build.
struct Request {
   generation: u64,
   source:     ShaderSource,
   resolution: u8,
   image:      Option<String>,
   images:     Vec<(String, String)>,
}

/// What waits for the compiler thread. Only the newest shader waits, so
/// a run of edits builds one shader at a time and drops those replaced
/// before their turn.
struct Queue {
   next:    Option<Request>,
   /// Whether the compiler thread runs, so it takes `next` when done.
   running: bool,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
   next:    None,
   running: false,
});

/// Builds what waits in [`QUEUE`] until nothing does.
fn compile_queued() {
   /// Clears `running` however the thread ends, so the next shader starts
   /// a compiler again.
   struct Done;
   impl Drop for Done {
      fn drop(&mut self) {
         QUEUE.lock().unwrap_or_else(PoisonError::into_inner).running = false;
      }
   }
   let _done = Done;
   loop {
      let mut queue = QUEUE.lock().unwrap_or_else(PoisonError::into_inner);
      let Some(request) = queue.next.take() else {
         return;
      };
      drop(queue);
      build(
         request.generation,
         &request.source,
         request.resolution,
         request.image.as_deref(),
         &request.images,
      );
   }
}

fn build(
   generation: u64,
   source: &ShaderSource,
   resolution: u8,
   image: Option<&str>,
   images: &[(String, String)],
) {
   let built = std::panic::catch_unwind(|| {
      if !shader::reads_image(source) {
         return shader::build(source, resolution);
      }
      // Where the pictures sit is written into the shader, so they're read
      // first.
      let (picture, placed) = load_pictures(image, images);
      let source = ShaderSource {
         images: placed,
         ..source.clone()
      };
      let mut bytecode = shader::build(&source, resolution)?;
      bytecode.image = Some(picture);
      Ok::<_, String>(bytecode)
   });
   let program = match built {
      Ok(Ok(bytecode)) => Program::Ready(Arc::new(bytecode)),
      Ok(Err(err)) => {
         warn!("theme shader: {err}, drawing the plain background");
         Program::Failed
      },
      Err(_) => {
         warn!("theme shader: compiling panicked, drawing the plain background");
         Program::Failed
      },
   };
   store(generation, program, true);
}

/// The picture a shader reading `sunbird_image` gets and where each of the
/// theme's pictures sits in it: what its `@image` names alone, or packed
/// with what its named `@image` tags name. One that can't be read is one
/// black pixel.
fn load_pictures(image: Option<&str>, images: &[(String, String)]) -> (Picture, Vec<Placed>) {
   if images.is_empty() {
      let Some(image) = image else {
         warn!("theme shader: the shader reads sunbird_image but the theme has no @image");
         return (Picture::missing(), Vec::new());
      };
      return (load_picture("", image, picture::share(1)), Vec::new());
   }
   let names = std::iter::once("").chain(images.iter().map(|(name, _)| name.as_str()));
   // Each shrinks as it loads, so only what the packed picture can hold of
   // it stays in memory.
   let share = picture::share(images.len() + usize::from(image.is_some()));
   let pictures =
      std::iter::once(image.map_or_else(Picture::missing, |image| load_picture("", image, share)))
         .chain(
            images
               .iter()
               .map(|(name, image)| load_picture(name, image, share)),
         )
         .collect();
   let (picture, rects) = picture::pack(pictures);
   info!(
      "theme shader: packed {} pictures into {}x{}",
      images.len() + 1,
      picture.width,
      picture.height
   );
   let placed = names
      .zip(rects)
      .map(|(name, rect)| {
         Placed {
            name: name.to_owned(),
            rect,
         }
      })
      .collect();
   (picture, placed)
}

/// The picture `image` names, for the `@image` tag `name` names (empty for
/// the unnamed one), shrunk to at most `pixels`, or one black pixel when it
/// can't be read.
fn load_picture(name: &str, image: &str, pixels: u64) -> Picture {
   let dir = THEMES
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .clone()
      .unwrap_or_default();
   match picture::load(image, &dir, pixels) {
      Ok(picture) => {
         info!(
            "theme shader: read a {}x{} picture",
            picture.width, picture.height
         );
         picture
      },
      Err(err) => {
         let named = if image.starts_with("data:") {
            "the data: URL"
         } else {
            image
         };
         let tag = if name.is_empty() {
            "@image".to_owned()
         } else {
            format!("@image {name}")
         };
         warn!("theme shader: {tag} {named}: {err}, reading black instead");
         Picture::missing()
      },
   }
}

/// Hands `program` to the clear hook, unless a newer theme came since.
fn publish(generation: u64, program: Program) {
   store(generation, program, false);
}

/// [`publish`], or with `compiled` only while that shader still waits for
/// its compiler, so one stopped while it compiled stays stopped.
fn store(generation: u64, program: Program, compiled: bool) {
   let ready = matches!(program, Program::Ready(_));
   let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
   let Some(current) = shared.as_mut().filter(|s| {
      s.generation == generation && (!compiled || matches!(s.program, Program::Pending))
   }) else {
      return;
   };
   current.program = program;
   current.started = Instant::now();
   READY.store(ready, Ordering::Release);
   listen(current.source.as_ref().filter(|_| ready));
   drop(shared);
   changed();
   crate::redraw();
}

/// Lets the inputs `source` reads listen, or none for `None`, so nothing
/// is parsed or measured for a shader that doesn't draw.
fn listen(source: Option<&ShaderSource>) {
   events::listen(source.is_some());
   #[cfg(any(windows, target_os = "linux"))]
   audio::listen(source.is_some_and(shader::reads_audio));
}

/// Drops the shader of `generation` after it failed to draw, leaving the
/// opaque clear.
pub fn fail(generation: u64, err: &str) {
   warn!("theme shader: {err}, drawing the plain background");
   publish(generation, Program::Failed);
}

/// What to draw this frame, or `None` when no theme has a shader.
pub fn job() -> Option<Job> {
   let shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
   let job = shared
      .as_ref()
      .filter(|s| s.source.is_some())
      .map(|current| {
         Job {
            generation: current.generation,
            program:    current.program.clone(),
            fallback:   current.fallback,
            time:       current.started.elapsed().as_secs_f32(),
         }
      });
   drop(shared);
   job
}

/// Whether backgrounds can draw on this Discord.
fn drawable() -> bool {
   #[cfg(windows)]
   if FOUND.get().is_none() {
      return false;
   }
   !undrawable()
}

fn changed() {
   #[cfg(any(windows, target_os = "linux"))]
   {
      static WARNED: AtomicBool = AtomicBool::new(false);
      // A compile, a theme change and unload can reach here from different threads.
      let _shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
      let ready = READY.load(Ordering::Acquire);
      if !crate::keep_frames(ready) && ready && !WARNED.swap(true, Ordering::Relaxed) {
         warn!("theme shader: Sunbird couldn't keep frames running on this build");
      }
   }
   #[cfg(target_os = "macos")]
   if active() {
      metal::start();
   }
}

#[cfg(any(windows, target_os = "linux"))]
thread_local! {
   /// Renderer draws running on this thread under start number `.0`, more
   /// than one when a draw renders part of its scene into a texture of its
   /// own.
   static DEPTH: Cell<(u64, usize)> = const { Cell::new((0, 0)) };
   /// Whether the outermost draw on this thread armed the clear hook.
   static ARMED: Cell<bool> = const { Cell::new(false) };
}

/// Sunbird's draw callback: `entering` before GPUI draws with `renderer`,
/// then not after. Arms the clear hook for the outermost draw only, since
/// an inner one draws into a texture the window draw then shows.
#[cfg(any(windows, target_os = "linux"))]
pub fn on_draw(renderer: usize, entering: bool) {
   if !running() {
      return;
   }
   let start = STARTS.load(Ordering::Acquire);
   let (counted, depth) = DEPTH.get();
   // A draw that began under an earlier start never told this one it ended.
   let depth = if counted == start { depth } else { 0 };
   if !entering {
      let depth = depth.saturating_sub(1);
      DEPTH.set((start, depth));
      if depth == 0 && ARMED.replace(false) {
         #[cfg(windows)]
         d3d11::disarm();
         #[cfg(target_os = "linux")]
         vulkan::disarm();
      }
      return;
   }
   DEPTH.set((start, depth + 1));
   if depth > 0 {
      return;
   }
   ARMED.set(false);
   let active = ACTIVE.load(Ordering::Acquire);
   let blur = active && BLUR.load(Ordering::Acquire);
   #[cfg(windows)]
   {
      d3d11::forget_frame();
      window::sync_blur(renderer, blur);
      if !active {
         d3d11::drop_pipeline();
      } else if let Some(found) = FOUND.get() {
         ARMED.set(d3d11::arm(renderer, found));
      }
   }
   #[cfg(target_os = "linux")]
   {
      blur::sync(vulkan::main_window(), blur);
      if active {
         ARMED.set(vulkan::arm(renderer));
      } else {
         vulkan::drop_pipeline();
      }
   }
}

/// Draws inside a hooked clear right now, so `stop` waits for them before
/// releasing what they use.
#[cfg(windows)]
pub static DRAWING: AtomicUsize = AtomicUsize::new(0);
