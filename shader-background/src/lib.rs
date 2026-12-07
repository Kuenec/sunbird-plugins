//! Draws a theme's `@shader background { ... }` behind Discord's window.
//!
//! The drawing runs in a native library (`native/`) inside Discord's process,
//! which reads the active theme itself. This half loads it, hands it the
//! gateway events shaders react to, and shows the active theme's `@param`
//! tags on the settings page, sending the library what the user picks.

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
      defer,
      running_on,
      sleep,
   },
   json::Value,
   log::{
      Level,
      write,
   },
   native,
   settings::{
      Choice,
      Kind,
      Select,
      Spec,
      SwitchSpec,
      Value as SettingValue,
      define,
      get,
   },
   storage,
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

/// How often the settings page follows the active theme, in milliseconds.
/// The library reads the theme as often.
const FOLLOW_MS: u32 = 500;
/// The key of the button that puts the shown theme's settings back to its
/// defaults. A parameter's key always holds a `/`, so they never clash.
const RESET: &str = "reset";

#[derive(Clone, Copy, sunbird_sdk::Tag)]
enum Hook {
   Ready,
   MessageCreate,
   TypingStart,
   VoiceStateUpdate,
   /// The loop that keeps the settings page on the active theme's `@param`s.
   Params,
}

impl Hook {
   const fn event(self) -> Option<Event> {
      match self {
         Self::Ready => Some(Event::Ready),
         Self::MessageCreate => Some(Event::MessageCreate),
         Self::TypingStart => Some(Event::TypingStart),
         Self::VoiceStateUpdate => Some(Event::VoiceStateUpdate),
         Self::Params => None,
      }
   }
}

/// One `@param` tag, as the library describes it.
struct Param {
   name:    String,
   label:   String,
   control: Control,
}

enum Control {
   Number {
      default: f64,
      min:     Option<f64>,
      max:     Option<f64>,
   },
   /// `#rrggbb`.
   Color(String),
   Switch(bool),
   Select(Vec<String>),
}

/// The theme the settings page shows.
struct Shown {
   /// Its file, which the settings are saved under, so each theme keeps its
   /// own.
   theme:  String,
   /// How many times its settings were reset. A plugin can't write its
   /// settings, so each reset moves them to keys nothing was picked under.
   resets: u64,
   params: Vec<Param>,
}

#[derive(Default)]
struct State {
   library:       Option<u32>,
   subscriptions: Vec<Subscription>,
   /// The library's last description, to redraw the page only when it
   /// changes.
   described:     String,
   shown:         Option<Shown>,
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
         let Some(event) = hook.event() else {
            continue;
         };
         match subscribe(hook.into(), event.name(), all) {
            Ok(subscription) => subscriptions.push(subscription),
            Err(err) => write(Level::Warn, &format!("{}: {err:?}", event.name())),
         }
      }
      STATE.with_borrow_mut(|state| {
         state.library = Some(library);
         state.subscriptions = subscriptions;
      });
      defer(Hook::Params.into(), 0);
      Ok(())
   }

   async fn deferred(tag: Hook, _id: u64) {
      if matches!(tag, Hook::Params) {
         loop {
            follow_params();
            sleep(FOLLOW_MS).await;
         }
      }
   }

   async fn setting_changed(_key: String, _value: SettingValue) {
      follow_params();
   }

   async fn setting_pressed(key: String) {
      if key != RESET {
         return;
      }
      let Some((theme, resets)) = STATE.with_borrow(|state| {
         state
            .shown
            .as_ref()
            .map(|shown| (shown.theme.clone(), shown.resets))
      }) else {
         return;
      };
      if let Err(err) = storage::set(&resets_key(&theme), &(resets + 1).to_string()) {
         write(
            Level::Warn,
            &format!("resetting {theme}'s settings: {err:?}"),
         );
         return;
      }
      // Drawn again under the new keys, which hold the defaults.
      STATE.with_borrow_mut(|state| state.described.clear());
      follow_params();
   }

   async fn gateway_event(tag: Hook, payload: &Payload) {
      let (Some(library), Some(event)) = (STATE.with_borrow(|state| state.library), tag.event())
      else {
         return;
      };
      forward(library, event.name(), &payload.json().to_text());
   }
}

/// Hands the library an event: its name, a newline, then its data.
fn forward(library: u32, name: &str, data: &str) {
   let arg = format!("{name}\n{data}");
   if let Err(err) = native::call(library, "sunbird_shader_event", arg.as_bytes()) {
      write(Level::Warn, &format!("forwarding {name}: {err}"));
   }
}

/// Sends the library what the user picked for the theme the page shows, and
/// redraws the page when the active theme or its `@param` tags changed.
fn follow_params() {
   let Some(library) = STATE.with_borrow(|state| state.library) else {
      return;
   };
   let sent = STATE.with_borrow(|state| state.shown.as_ref().map(picked));
   let Some(described) = exchange(library, sent.as_deref().unwrap_or_default()) else {
      return;
   };
   if STATE.with_borrow(|state| state.described == described) {
      return;
   }
   let shown = Value::parse(&described).and_then(|value| shown(&value));
   define(&shown.as_ref().map_or_else(Vec::new, specs));
   // `get` reads the keys `define` named, so the values go out now.
   if let Some(shown) = &shown {
      exchange(library, &picked(shown));
   }
   STATE.with_borrow_mut(|state| {
      state.described = described;
      state.shown = shown;
   });
}

/// Runs the library's `sunbird_shader_params`, which takes the picked values
/// and answers the active theme's parameters.
fn exchange(library: u32, picked: &str) -> Option<String> {
   match native::call(library, "sunbird_shader_params", picked.as_bytes()) {
      Ok(answer) => String::from_utf8(answer?).ok(),
      Err(err) => {
         write(Level::Warn, &format!("reading the theme's settings: {err}"));
         None
      },
   }
}

/// The theme and parameters in the library's description, None while the
/// active theme has no shader.
fn shown(described: &Value) -> Option<Shown> {
   let theme = described.get("theme")?.text()?;
   Some(Shown {
      resets: storage::get(&resets_key(&theme))
         .and_then(|text| text.trim().parse().ok())
         .unwrap_or(0),
      theme,
      params: described
         .get("params")?
         .items()
         .iter()
         .filter_map(param)
         .collect(),
   })
}

fn param(value: &Value) -> Option<Param> {
   let name = value.get("name")?.text()?;
   let label = value
      .get("label")
      .and_then(|label| label.text())
      .unwrap_or_else(|| name.clone());
   let default = value.get("default");
   let control = match value.get("kind")?.text()?.as_str() {
      "number" => {
         Control::Number {
            default: default?.number()?,
            min:     value.get("min").and_then(|min| min.number()),
            max:     value.get("max").and_then(|max| max.number()),
         }
      },
      "color" => Control::Color(default?.text()?),
      "switch" => Control::Switch(default?.boolean()?),
      "select" => {
         Control::Select(
            value
               .get("options")?
               .items()
               .iter()
               .filter_map(Value::text)
               .collect(),
         )
      },
      _ => return None,
   };
   Some(Param {
      name,
      label,
      control,
   })
}

/// Where the value of `name` is saved for the theme `shown`.
fn key(shown: &Shown, name: &str) -> String {
   match shown.resets {
      0 => format!("{}/{name}", shown.theme),
      resets => format!("{}/{resets}/{name}", shown.theme),
   }
}

/// Where the number of resets of `theme`'s settings is stored.
fn resets_key(theme: &str) -> String {
   format!("resets/{theme}")
}

/// The settings page for `shown`, with the reset button under the
/// parameters.
fn specs(shown: &Shown) -> Vec<Spec> {
   let mut specs: Vec<Spec> = shown
      .params
      .iter()
      .map(|param| {
         let (kind, description) = match &param.control {
            Control::Number { default, min, max } => {
               let range = match (min, max) {
                  (Some(min), Some(max)) => Some(format!("From {min} to {max}.")),
                  (Some(min), None) => Some(format!("{min} or more.")),
                  (None, Some(max)) => Some(format!("Up to {max}.")),
                  (None, None) => None,
               };
               (Kind::Number(*default), range)
            },
            Control::Color(default) => {
               (
                  Kind::Text(default.clone()),
                  Some(format!(
                     "A color like {default}. Anything else uses that one."
                  )),
               )
            },
            Control::Switch(default) => {
               (
                  Kind::Switch(SwitchSpec {
                     default: *default,
                     holds:   None,
                  }),
                  None,
               )
            },
            Control::Select(options) => {
               (
                  Kind::Select(Select {
                     options: options
                        .iter()
                        .map(|option| {
                           Choice {
                              value: option.clone(),
                              label: option.clone(),
                           }
                        })
                        .collect(),
                     default: options.first().cloned().unwrap_or_default(),
                  }),
                  None,
               )
            },
         };
         Spec {
            key: key(shown, &param.name),
            title: param.label.clone(),
            description,
            kind,
         }
      })
      .collect();
   if !specs.is_empty() {
      specs.push(Spec {
         key:         RESET.to_owned(),
         title:       "Reset to defaults".to_owned(),
         description: Some("Puts every setting above back to the theme's own value.".to_owned()),
         kind:        Kind::Button(None),
      });
   }
   specs
}

/// What the user picked for `shown`, as `sunbird_shader_params` takes it.
fn picked(shown: &Shown) -> String {
   let values: Vec<String> = shown
      .params
      .iter()
      .filter_map(|param| {
         let value = match get(&key(shown, &param.name)) {
            SettingValue::Switch(on) => on.to_json(),
            SettingValue::Text(text) => text.trim().to_json(),
            SettingValue::Number(number) => number.to_json(),
            SettingValue::None => return None,
         };
         Some(format!("{}:{value}", param.name.to_json()))
      })
      .collect();
   format!(
      "{{\"theme\":{},\"values\":{{{}}}}}",
      shown.theme.to_json(),
      values.join(",")
   )
}
