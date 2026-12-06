//! `@backdrop blur` on Linux. Only the compositor can blur what is behind a
//! window. Wayland clients ask for it through `ext_background_effect_v1`,
//! which recent `KWin` offers, or through `org_kde_kwin_blur_manager`, which
//! older `KWin` offers while its Blur effect is on. This binds one of them on
//! GPUI's own connection, through a registry on a queue of its own: GPUI's
//! reads fill it and each window draw dispatches what came, so nothing here
//! blocks. It then asks for blur behind the main window's whole surface,
//! which the next commit GPUI makes applies. Other compositors, and `X11`,
//! show the desktop unblurred.

use std::{
   ffi::{
      CStr,
      c_char,
      c_int,
      c_void,
   },
   ptr,
   sync::{
      Mutex,
      MutexGuard,
      OnceLock,
      PoisonError,
      atomic::{
         AtomicBool,
         AtomicPtr,
         AtomicU32,
         Ordering,
      },
   },
};

use crate::input::Window;

/// `struct wl_message`.
#[repr(C)]
struct Message {
   name:      *const c_char,
   signature: *const c_char,
   types:     *const *const Interface,
}

/// `struct wl_interface`.
#[repr(C)]
struct Interface {
   name:         *const c_char,
   version:      c_int,
   method_count: c_int,
   methods:      *const Message,
   event_count:  c_int,
   events:       *const Message,
}

/// `struct wl_registry_listener`.
#[repr(C)]
struct RegistryListener {
   global: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_char, u32),
   remove: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

/// `struct ext_background_effect_manager_v1_listener`.
#[repr(C)]
struct EffectListener {
   capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

type MarshalFn =
   unsafe extern "C" fn(*mut c_void, u32, *const Interface, u32, u32, *mut u64) -> *mut c_void;

/// What this needs from libwayland-client.
struct Wayland {
   create_queue:    unsafe extern "C" fn(*mut c_void) -> *mut c_void,
   create_wrapper:  unsafe extern "C" fn(*mut c_void) -> *mut c_void,
   destroy_wrapper: unsafe extern "C" fn(*mut c_void),
   set_queue:       unsafe extern "C" fn(*mut c_void, *mut c_void),
   get_version:     unsafe extern "C" fn(*mut c_void) -> u32,
   add_listener:    unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
   dispatch_queue:  unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
   destroy:         unsafe extern "C" fn(*mut c_void),
   marshal:         MarshalFn,
   registry:        *const Interface,
   compositor:      *const Interface,
   surface:         *const Interface,
   region:          *const Interface,
}

/// The blur interfaces, built once and never freed.
struct Protocol {
   kde_manager: *const Interface,
   kde_blur:    *const Interface,
   ext_manager: *const Interface,
   ext_effect:  *const Interface,
}

// SAFETY: both hold function pointers and pointers to data that is never
// written after it is built, libwayland's own or leaked here.
unsafe impl Send for Wayland {}
// SAFETY: as above.
unsafe impl Sync for Wayland {}
// SAFETY: as above.
unsafe impl Send for Protocol {}
// SAFETY: as above.
unsafe impl Sync for Protocol {}

/// Which protocol the bound manager speaks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
   /// `ext_background_effect_manager_v1`, with `wl_compositor` for regions.
   Ext,
   /// `org_kde_kwin_blur_manager`.
   Kde,
}

struct State {
   /// The queue and registry looking for a manager, null before.
   queue:      *mut c_void,
   registry:   *mut c_void,
   /// Window draws that dispatched the registry without finding one.
   waited:     u32,
   /// The bound manager, null until bound, and what it speaks.
   manager:    *mut c_void,
   kind:       Kind,
   /// `wl_compositor`, bound with the `ext` manager to make regions.
   compositor: *mut c_void,
   /// The surface blurred, with the object blurring it.
   blurred:    Option<(usize, *mut c_void)>,
}

// SAFETY: proxies are only used under the lock, and libwayland's requests
// are thread-safe.
unsafe impl Send for State {}

const MARSHAL_DESTROY: u32 = 1;
const DISPLAY_GET_REGISTRY: u32 = 1;
const REGISTRY_BIND: u32 = 0;
const COMPOSITOR_CREATE_REGION: u32 = 1;
const REGION_DESTROY: u32 = 0;
const REGION_ADD: u32 = 1;
const KDE_CREATE: u32 = 0;
const KDE_UNSET: u32 = 1;
const KDE_BLUR_COMMIT: u32 = 0;
const KDE_BLUR_SET_REGION: u32 = 1;
const KDE_BLUR_RELEASE: u32 = 2;
const EXT_DESTROY: u32 = 0;
const EXT_GET_EFFECT: u32 = 1;
const EXT_EFFECT_DESTROY: u32 = 0;
const EXT_EFFECT_SET_BLUR_REGION: u32 = 1;
/// `ext_background_effect_manager_v1.capability.blur`.
const EXT_CAN_BLUR: u32 = 1;
const KDE_MANAGER: &CStr = c"org_kde_kwin_blur_manager";
const EXT_MANAGER: &CStr = c"ext_background_effect_manager_v1";
const COMPOSITOR: &CStr = c"wl_compositor";
/// Sides of the blur region, which the compositor clips to the surface.
const WHOLE: u64 = 1 << 24;
/// Window draws to wait for a manager before saying there is none, a few
/// seconds' worth.
const WAIT: u32 = 300;

static STATE: Mutex<State> = Mutex::new(State {
   queue:      ptr::null_mut(),
   registry:   ptr::null_mut(),
   waited:     0,
   manager:    ptr::null_mut(),
   kind:       Kind::Ext,
   compositor: ptr::null_mut(),
   blurred:    None,
});
/// GPUI's `wl_display`, from the Vulkan surface it created.
static DISPLAY: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
/// Global names the registry announced, 0 until it does.
static KDE_NAME: AtomicU32 = AtomicU32::new(0);
static EXT_NAME: AtomicU32 = AtomicU32::new(0);
static COMPOSITOR_NAME: AtomicU32 = AtomicU32::new(0);

fn state() -> MutexGuard<'static, State> {
   STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keeps the `wl_display` a Vulkan surface was made on.
pub fn note_display(display: *mut c_void) {
   DISPLAY.store(display, Ordering::Release);
}

/// Blurs behind `window` when `blur`, or stops. Called on every window
/// draw, so it does nothing unless that changes.
pub fn sync(window: Option<Window>, blur: bool) {
   let mut state = state();
   let want = match window {
      Some(Window::Wayland(surface)) if blur => Some(surface),
      Some(Window::X11(_)) if blur => {
         tell_once(
            "theme shader: @backdrop blur needs a Wayland compositor that blurs, like KWin, the \
             desktop shows unblurred",
         );
         None
      },
      _ => None,
   };
   if want.is_some()
      && state.kind == Kind::Ext
      && !state.manager.is_null()
      && let Some(lib) = wayland()
   {
      // SAFETY: GPUI's live display and the queue made on it, which only
      // holds the manager's capabilities.
      unsafe { (lib.dispatch_queue)(DISPLAY.load(Ordering::Acquire), state.queue) };
   }
   if state.blurred.map(|(surface, _)| surface) == want {
      return;
   }
   let Some(lib) = wayland() else {
      return;
   };
   if let Some((surface, object)) = state.blurred.take() {
      // SAFETY: a live manager and blur object, and the surface they were
      // made for.
      unsafe { unblur(lib, &state, surface, object) };
   }
   let Some(surface) = want else {
      return;
   };
   if state.manager.is_null() {
      // SAFETY: GPUI's display, which lives as long as the process.
      unsafe { find_manager(lib, &mut state) };
      if state.manager.is_null() {
         return;
      }
   }
   // SAFETY: a live manager and GPUI's live surface on its connection.
   let object = unsafe { blur_behind(lib, &state, surface) };
   if !object.is_null() {
      state.blurred = Some((surface, object));
   }
}

/// Stops blurring behind `surface` before it is destroyed, while requests
/// can still name it.
pub fn forget(surface: usize) {
   let mut state = state();
   if state.blurred.is_some_and(|(blurred, _)| blurred == surface)
      && let (Some(lib), Some((surface, object))) = (wayland(), state.blurred.take())
   {
      // SAFETY: a live manager and blur object, and the surface they were
      // made for, which the caller says still lives.
      unsafe { unblur(lib, &state, surface, object) };
   }
}

/// Asks for blur behind all of `surface`, returning the object that keeps
/// it, or null.
///
/// # Safety
///
/// `state` holds a live manager, and `surface` is a live `wl_surface` on its
/// connection without a blur object of this client's.
unsafe fn blur_behind(lib: &Wayland, state: &State, surface: usize) -> *mut c_void {
   let protocol = protocol(lib);
   // SAFETY: requests on live proxies, with the arguments their signatures
   // take.
   unsafe {
      match state.kind {
         Kind::Ext => {
            let effect = marshal(
               lib,
               state.manager,
               EXT_GET_EFFECT,
               protocol.ext_effect,
               0,
               &mut [0, surface as u64],
            );
            let region = marshal(
               lib,
               state.compositor,
               COMPOSITOR_CREATE_REGION,
               lib.region,
               0,
               &mut [0],
            );
            if !effect.is_null() && !region.is_null() {
               marshal(lib, region, REGION_ADD, ptr::null(), 0, &mut [
                  0, 0, WHOLE, WHOLE,
               ]);
               // A null region would remove the effect here.
               marshal(
                  lib,
                  effect,
                  EXT_EFFECT_SET_BLUR_REGION,
                  ptr::null(),
                  0,
                  &mut [region as u64],
               );
            }
            if !region.is_null() {
               marshal(
                  lib,
                  region,
                  REGION_DESTROY,
                  ptr::null(),
                  MARSHAL_DESTROY,
                  &mut [],
               );
            }
            effect
         },
         Kind::Kde => {
            let blur = marshal(lib, state.manager, KDE_CREATE, protocol.kde_blur, 0, &mut [
               0,
               surface as u64,
            ]);
            if !blur.is_null() {
               // KWin reads a null region as the whole surface.
               marshal(lib, blur, KDE_BLUR_SET_REGION, ptr::null(), 0, &mut [0]);
               marshal(lib, blur, KDE_BLUR_COMMIT, ptr::null(), 0, &mut []);
            }
            blur
         },
      }
   }
}

/// Stops the blur `object` keeps behind `surface` and destroys it.
///
/// # Safety
///
/// `state` holds the live manager `object` was made by, for `surface`.
unsafe fn unblur(lib: &Wayland, state: &State, surface: usize, object: *mut c_void) {
   // SAFETY: requests on live proxies, with the arguments their signatures
   // take; each destroys the object it is sent on last.
   unsafe {
      match state.kind {
         Kind::Ext => {
            marshal(
               lib,
               object,
               EXT_EFFECT_DESTROY,
               ptr::null(),
               MARSHAL_DESTROY,
               &mut [],
            );
         },
         Kind::Kde => {
            marshal(lib, state.manager, KDE_UNSET, ptr::null(), 0, &mut [
               surface as u64,
            ]);
            marshal(
               lib,
               object,
               KDE_BLUR_RELEASE,
               ptr::null(),
               MARSHAL_DESTROY,
               &mut [],
            );
         },
      }
   }
}

fn tell_once(message: &str) {
   static TOLD: AtomicBool = AtomicBool::new(false);
   if !TOLD.swap(true, Ordering::Relaxed) {
      info!("{message}");
   }
}

/// Sends request `opcode` on `proxy`, creating an `interface` proxy for a
/// `new_id` among `args`. libwayland writes that proxy into its argument,
/// so `args` has to be writable: a constant `&[0]` would sit in read-only
/// memory and crash it.
///
/// # Safety
///
/// `proxy` is live and `args` match the request's signature.
unsafe fn marshal(
   lib: &Wayland,
   proxy: *mut c_void,
   opcode: u32,
   interface: *const Interface,
   flags: u32,
   args: &mut [u64],
) -> *mut c_void {
   // A request without arguments still takes a pointer.
   let mut none = [0_u64];
   let args = if args.is_empty() { &mut none[..] } else { args };
   // SAFETY: forwarded from the caller.
   unsafe {
      let version = (lib.get_version)(proxy);
      (lib.marshal)(proxy, opcode, interface, version, flags, args.as_mut_ptr())
   }
}

/// Binds global `name` on `registry` as `interface` at `version`.
///
/// # Safety
///
/// `registry` is live and announced `name` with at least `version`.
unsafe fn bind(
   lib: &Wayland,
   registry: *mut c_void,
   name: u32,
   interface: *const Interface,
   version: u32,
) -> *mut c_void {
   // SAFETY: the caller's interface is a live `wl_interface`.
   let interface_name = unsafe { (*interface).name };
   let mut args = [
      u64::from(name),
      interface_name as u64,
      u64::from(version),
      0,
   ];
   // SAFETY: `wl_registry.bind(name, interface, version, id)` on the live
   // registry.
   unsafe {
      (lib.marshal)(
         registry,
         REGISTRY_BIND,
         interface,
         version,
         0,
         args.as_mut_ptr(),
      )
   }
}

/// Looks for a blur manager on GPUI's connection, binding it once the
/// registry announced one.
///
/// # Safety
///
/// The noted display is GPUI's, live for the rest of the process.
unsafe fn find_manager(lib: &Wayland, state: &mut State) {
   unsafe extern "C" fn global(
      _data: *mut c_void,
      _registry: *mut c_void,
      name: u32,
      interface: *const c_char,
      _version: u32,
   ) {
      if interface.is_null() {
         return;
      }
      // SAFETY: libwayland passes the interface's NUL-terminated name.
      let interface = unsafe { CStr::from_ptr(interface) };
      let found = if interface == EXT_MANAGER {
         &EXT_NAME
      } else if interface == KDE_MANAGER {
         &KDE_NAME
      } else if interface == COMPOSITOR {
         &COMPOSITOR_NAME
      } else {
         return;
      };
      found.store(name, Ordering::Release);
   }

   const unsafe extern "C" fn remove(_data: *mut c_void, _registry: *mut c_void, _name: u32) {}

   unsafe extern "C" fn capabilities(_data: *mut c_void, _manager: *mut c_void, flags: u32) {
      static SAID: AtomicU32 = AtomicU32::new(u32::MAX);
      let can = flags & EXT_CAN_BLUR != 0;
      if SAID.swap(u32::from(can), Ordering::Relaxed) != u32::from(can) {
         if can {
            info!("theme shader: the compositor blurs behind the window");
         } else {
            info!(
               "theme shader: the compositor can't blur right now (KDE's Blur desktop effect \
                off?), the desktop shows unblurred"
            );
         }
      }
   }

   static REGISTRY_LISTENER: RegistryListener = RegistryListener { global, remove };
   static EFFECT_LISTENER: EffectListener = EffectListener { capabilities };

   let display = DISPLAY.load(Ordering::Acquire);
   if display.is_null() || state.waited > WAIT {
      return;
   }
   // SAFETY: a live display. The registry goes on a queue of its own,
   // which only this dispatches, and its events come with GPUI's reads.
   unsafe {
      if state.registry.is_null() {
         let queue = (lib.create_queue)(display);
         let wrapper = (lib.create_wrapper)(display);
         if queue.is_null() || wrapper.is_null() {
            state.waited = WAIT + 1;
            return;
         }
         (lib.set_queue)(wrapper, queue);
         let registry = marshal(lib, wrapper, DISPLAY_GET_REGISTRY, lib.registry, 0, &mut [
            0,
         ]);
         (lib.destroy_wrapper)(wrapper);
         if registry.is_null() {
            state.waited = WAIT + 1;
            return;
         }
         (lib.add_listener)(
            registry,
            (&raw const REGISTRY_LISTENER).cast(),
            ptr::null_mut(),
         );
         state.queue = queue;
         state.registry = registry;
         return;
      }
      (lib.dispatch_queue)(display, state.queue);
   }
   // SAFETY: the registry is live, on the noted display.
   if !unsafe { bind_manager(lib, state, &EFFECT_LISTENER) } {
      state.waited += 1;
      if state.waited > WAIT {
         info!(
            "theme shader: the compositor offers neither {} nor {}, the desktop shows unblurred",
            EXT_MANAGER.to_string_lossy(),
            KDE_MANAGER.to_string_lossy()
         );
      }
      return;
   }
   // SAFETY: the registry isn't needed after binding; the managers stay on
   // its queue, which `sync` dispatches for capabilities.
   unsafe { (lib.destroy)(state.registry) };
   state.registry = ptr::null_mut();
   if state.manager.is_null() || (state.kind == Kind::Ext && state.compositor.is_null()) {
      // SAFETY: what `bind_manager` bound, which nothing holds yet.
      unsafe { unbind(lib, state) };
      state.waited = WAIT + 1;
   }
}

/// Lets go of the manager and `wl_compositor`, when bound.
///
/// # Safety
///
/// Each is null or a live proxy nothing else holds.
unsafe fn unbind(lib: &Wayland, state: &mut State) {
   // SAFETY: forwarded from the caller. The `ext` manager has a destructor
   // request, the others none.
   unsafe {
      if !state.manager.is_null() {
         if state.kind == Kind::Ext {
            marshal(
               lib,
               state.manager,
               EXT_DESTROY,
               ptr::null(),
               MARSHAL_DESTROY,
               &mut [],
            );
         } else {
            (lib.destroy)(state.manager);
         }
      }
      if !state.compositor.is_null() {
         (lib.destroy)(state.compositor);
      }
   }
   state.manager = ptr::null_mut();
   state.compositor = ptr::null_mut();
}

/// Binds the manager the registry announced, preferring `ext`, and returns
/// whether it announced one.
///
/// # Safety
///
/// `state.registry` is live.
unsafe fn bind_manager(
   lib: &Wayland,
   state: &mut State,
   listener: &'static EffectListener,
) -> bool {
   let ext = EXT_NAME.load(Ordering::Acquire);
   let compositor = COMPOSITOR_NAME.load(Ordering::Acquire);
   let kde = KDE_NAME.load(Ordering::Acquire);
   let protocol = protocol(lib);
   // SAFETY: binds globals the live registry announced, at version 1, which
   // every version of them offers.
   unsafe {
      if ext != 0 && compositor != 0 {
         state.compositor = bind(lib, state.registry, compositor, lib.compositor, 1);
         state.manager = bind(lib, state.registry, ext, protocol.ext_manager, 1);
         state.kind = Kind::Ext;
         if !state.manager.is_null() {
            (lib.add_listener)(
               state.manager,
               ptr::from_ref(listener).cast(),
               ptr::null_mut(),
            );
         }
      } else if kde != 0 {
         state.manager = bind(lib, state.registry, kde, protocol.kde_manager, 1);
         state.kind = Kind::Kde;
         if !state.manager.is_null() {
            info!("theme shader: the compositor blurs behind the window");
         }
      } else {
         return false;
      }
   }
   true
}

/// `found` as the function pointer `F`.
///
/// # Safety
///
/// `F` is the signature of the symbol `found` is.
const unsafe fn as_fn<F: Copy>(found: *mut c_void) -> F {
   const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
   // SAFETY: forwarded from the caller.
   unsafe { std::mem::transmute_copy::<*mut c_void, F>(&found) }
}

/// libwayland-client's entry points, or `None` when one is missing.
fn wayland() -> Option<&'static Wayland> {
   static WAYLAND: OnceLock<Option<Wayland>> = OnceLock::new();
   WAYLAND
      .get_or_init(|| {
         // SAFETY: Discord already loaded it, and names are NUL-terminated.
         let lib = unsafe { libc::dlopen(c"libwayland-client.so.0".as_ptr(), libc::RTLD_NOW) };
         if lib.is_null() {
            return None;
         }
         let sym = |name: &CStr| {
            // SAFETY: a live handle and a NUL-terminated name.
            let found = unsafe { libc::dlsym(lib, name.as_ptr()) };
            (!found.is_null()).then_some(found)
         };
         // SAFETY: each symbol has the signature of its field, as
         // libwayland-client's headers declare it.
         let loaded = unsafe {
            Some(Wayland {
               create_queue:    as_fn(sym(c"wl_display_create_queue")?),
               create_wrapper:  as_fn(sym(c"wl_proxy_create_wrapper")?),
               destroy_wrapper: as_fn(sym(c"wl_proxy_wrapper_destroy")?),
               set_queue:       as_fn(sym(c"wl_proxy_set_queue")?),
               get_version:     as_fn(sym(c"wl_proxy_get_version")?),
               add_listener:    as_fn(sym(c"wl_proxy_add_listener")?),
               dispatch_queue:  as_fn(sym(c"wl_display_dispatch_queue_pending")?),
               destroy:         as_fn(sym(c"wl_proxy_destroy")?),
               marshal:         as_fn(sym(c"wl_proxy_marshal_array_flags")?),
               registry:        sym(c"wl_registry_interface")?.cast(),
               compositor:      sym(c"wl_compositor_interface")?.cast(),
               surface:         sym(c"wl_surface_interface")?.cast(),
               region:          sym(c"wl_region_interface")?.cast(),
            })
         };
         if loaded.is_none() {
            info!("theme shader: libwayland-client is older than 1.20, no blur");
         }
         loaded
      })
      .as_ref()
}

/// The blur interfaces, as wayland-scanner would write them.
fn protocol(lib: &Wayland) -> &'static Protocol {
   const fn message(
      name: &'static CStr,
      signature: &'static CStr,
      types: &'static [*const Interface],
   ) -> Message {
      Message {
         name:      name.as_ptr(),
         signature: signature.as_ptr(),
         types:     types.as_ptr(),
      }
   }

   fn interface(
      name: &'static CStr,
      methods: Vec<Message>,
      events: Vec<Message>,
   ) -> &'static Interface {
      let methods: &'static [Message] = methods.leak();
      let events: &'static [Message] = events.leak();
      Box::leak(Box::new(Interface {
         name:         name.as_ptr(),
         version:      1,
         method_count: c_int::try_from(methods.len()).unwrap_or(0),
         methods:      methods.as_ptr(),
         event_count:  c_int::try_from(events.len()).unwrap_or(0),
         events:       if events.is_empty() {
            ptr::null()
         } else {
            events.as_ptr()
         },
      }))
   }

   fn types(list: Vec<*const Interface>) -> &'static [*const Interface] {
      list.leak()
   }

   static PROTOCOL: OnceLock<Protocol> = OnceLock::new();
   PROTOCOL.get_or_init(|| {
      let none = types(vec![ptr::null()]);
      let kde_blur = interface(
         c"org_kde_kwin_blur",
         vec![
            message(c"commit", c"", none),
            message(c"set_region", c"?o", types(vec![lib.region])),
            message(c"release", c"", none),
         ],
         Vec::new(),
      );
      let kde_manager = interface(
         KDE_MANAGER,
         vec![
            message(
               c"create",
               c"no",
               types(vec![ptr::from_ref(kde_blur), lib.surface]),
            ),
            message(c"unset", c"o", types(vec![lib.surface])),
         ],
         Vec::new(),
      );
      let ext_effect = interface(
         c"ext_background_effect_surface_v1",
         vec![
            message(c"destroy", c"", none),
            message(c"set_blur_region", c"?o", types(vec![lib.region])),
         ],
         Vec::new(),
      );
      let ext_manager = interface(
         EXT_MANAGER,
         vec![
            message(c"destroy", c"", none),
            message(
               c"get_background_effect",
               c"no",
               types(vec![ptr::from_ref(ext_effect), lib.surface]),
            ),
         ],
         vec![message(c"capabilities", c"u", none)],
      );
      Protocol {
         kde_manager: ptr::from_ref(kde_manager),
         kde_blur:    ptr::from_ref(kde_blur),
         ext_manager: ptr::from_ref(ext_manager),
         ext_effect:  ptr::from_ref(ext_effect),
      }
   })
}
