//! Draws a theme's `@shader background { ... }` behind Discord's window.
//!
//! The drawing runs in a native library (`native/`) inside Discord's process,
//! which reads the active theme itself, and what Sunbird's Themes tab saved
//! for its `@param` tags. This half loads it and hands it the gateway events
//! shaders react to.

use std::cell::RefCell;

use sunbird::plugin::{
   gateway::{
      Filter,
      Payload,
      Subscription,
      subscribe,
   },
   host::{
      current_user,
      running_on,
   },
   log::{
      Level,
      write,
   },
   native,
   types::Platform,
};
use sunbird_sdk::Event;

/// The library for each platform, pinned by hash. Set when building, so a
/// release and the libraries it was built with always match.
const WINDOWS: Option<(&str, &str)> = pinned(
   option_env!("SHADER_BACKGROUND_NATIVE_WINDOWS_X86_64_URL"),
   option_env!("SHADER_BACKGROUND_NATIVE_WINDOWS_X86_64_SHA256"),
);
const LINUX: Option<(&str, &str)> = pinned(
   option_env!("SHADER_BACKGROUND_NATIVE_LINUX_X86_64_URL"),
   option_env!("SHADER_BACKGROUND_NATIVE_LINUX_X86_64_SHA256"),
);
const MACOS: Option<(&str, &str)> = pinned(
   option_env!("SHADER_BACKGROUND_NATIVE_MACOS_ARM64_URL"),
   option_env!("SHADER_BACKGROUND_NATIVE_MACOS_ARM64_SHA256"),
);

const fn pinned(url: Option<&'static str>, sha256: Option<&'static str>) -> Option<(&'static str, &'static str)> {
   match (url, sha256) {
      (Some(url), Some(sha256)) => Some((url, sha256)),
      _ => None,
   }
}

#[derive(Clone, Copy, sunbird_sdk::Tag)]
enum Hook {
   Ready,
   MessageCreate,
   TypingStart,
   VoiceStateUpdate,
}

impl Hook {
   const fn event(self) -> Event {
      match self {
         Self::Ready => Event::Ready,
         Self::MessageCreate => Event::MessageCreate,
         Self::TypingStart => Event::TypingStart,
         Self::VoiceStateUpdate => Event::VoiceStateUpdate,
      }
   }
}

#[derive(Default)]
struct State {
   library:       Option<u32>,
   subscriptions: Vec<Subscription>,
}

thread_local! {
   static STATE: RefCell<State> = RefCell::default();
}

struct ShaderBackground;

#[sunbird_sdk::plugin(
   tags: Hook,
   grants: [gateway, native],
   description: "Draws a theme's @shader background behind Discord's window",
   version: "0.1.0",
   author: "acasamit, mantikafasi",
   platform: ["windows-x86_64", "linux-x86_64", "macos-arm64"],
   min_sunbird: "2026.12.06.2239",
   warning: "Downloads and runs native code inside Discord to draw background shaders",
)]
impl Plugin for ShaderBackground {
   async fn init() -> Result<(), String> {
      let (url, sha256) = match running_on() {
         Platform::Windows => WINDOWS,
         Platform::Linux => LINUX,
         Platform::Macos => MACOS,
         _ => None,
      }
      .ok_or("no native library for this platform in this build")?;
      let library = native::load(url.to_owned(), sha256.to_owned()).await?;
      // Loaded after READY, the library would never learn who you are.
      if let Some(me) = current_user() {
         forward(library, "current-user", &me.to_string());
      }
      let all = Filter {
         channel: None,
         guild:   None,
         author:  None,
      };
      let mut subscriptions = Vec::new();
      for hook in [Hook::Ready, Hook::MessageCreate, Hook::TypingStart, Hook::VoiceStateUpdate] {
         match subscribe(hook.into(), hook.event().name(), all) {
            Ok(subscription) => subscriptions.push(subscription),
            Err(err) => write(Level::Warn, &format!("{}: {err:?}", hook.event().name())),
         }
      }
      STATE.with_borrow_mut(|state| {
         state.library = Some(library);
         state.subscriptions = subscriptions;
      });
      Ok(())
   }

   async fn gateway_event(tag: Hook, payload: &Payload) {
      let Some(library) = STATE.with_borrow(|state| state.library) else {
         return;
      };
      forward(library, tag.event().name(), &payload.json().to_text());
   }
}

/// Hands the library an event: its name, a newline, then its data.
fn forward(library: u32, name: &str, data: &str) {
   let arg = format!("{name}\n{data}");
   if let Err(err) = native::call(library, "sunbird_shader_event", arg.as_bytes()) {
      write(Level::Warn, &format!("forwarding {name}: {err}"));
   }
}
