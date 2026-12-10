//! Follows the theme Sunbird applies, which it doesn't hand to native
//! libraries: about twice a second this reads `<home>/themes.json`
//! (`{"active": "<file>", "quick_css": "<css>", "settings": {"<file>":
//! {"<param>": <value>}}}`), and the active file in `<home>/themes` again
//! whenever its size or time changes. Quick CSS goes over the file, as
//! Sunbird applies it, and `settings` holds what its Themes tab saved for
//! each theme's `@param` tags. A theme a plugin applies without
//! saving it (`phoenix.themes.setCss`) isn't seen.

use std::{
   collections::BTreeMap,
   fs,
   path::{
      Path,
      PathBuf,
   },
   sync::{
      Mutex,
      PoisonError,
      mpsc::{
         self,
         RecvTimeoutError,
         Sender,
      },
   },
   thread::JoinHandle,
   time::{
      Duration,
      SystemTime,
   },
};

use serde::Deserialize;

use crate::{
   background,
   css::{
      self,
      Theme,
   },
   params,
};

const POLL: Duration = Duration::from_millis(500);
/// The largest theme file read; `@image` data URLs make some big.
const MAX_THEME_BYTES: u64 = 48 * 1024 * 1024;

/// `themes.json`, as Sunbird's `phoenix_themes::store::ThemeConfig` writes it.
#[derive(Default, Deserialize)]
struct Config {
   #[serde(default)]
   active:    Option<String>,
   #[serde(default)]
   quick_css: String,
   #[serde(default)]
   settings:  BTreeMap<String, BTreeMap<String, serde_json::Value>>,
}

/// The watcher thread, stopped by dropping its sender.
static WATCHER: Mutex<Option<(Sender<()>, JoinHandle<()>)>> = Mutex::new(None);

/// What the last look saw, so an unchanged theme isn't read again.
#[derive(PartialEq, Eq)]
struct Seen {
   active:    Option<String>,
   quick_css: String,
   file:      Option<(u64, SystemTime)>,
}

/// Starts following the theme in Sunbird's `home`.
pub fn start(home: PathBuf) {
   stop();
   let (tx, rx) = mpsc::channel::<()>();
   let spawned = std::thread::Builder::new()
      .name("sunbird-shader-theme".to_owned())
      .spawn(move || {
         let mut seen = None;
         loop {
            crate::guard((), || look(&home, &mut seen));
            match rx.recv_timeout(POLL) {
               Err(RecvTimeoutError::Timeout) => {},
               _ => return,
            }
         }
      });
   match spawned {
      Ok(handle) => *WATCHER.lock().unwrap_or_else(PoisonError::into_inner) = Some((tx, handle)),
      Err(err) => warn!("theme shader: starting the theme watcher: {err}"),
   }
}

/// Stops following the theme, once the watcher finished its look.
pub fn stop() {
   let watcher = WATCHER
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .take();
   if let Some((tx, handle)) = watcher {
      drop(tx);
      let _ = handle.join();
   }
}

/// The themes folder in `home`.
pub fn themes_dir(home: &Path) -> PathBuf {
   home.join("themes")
}

fn look(home: &Path, seen: &mut Option<Seen>) {
   let mut config = fs::read(home.join("themes.json"))
      .ok()
      .and_then(|bytes| serde_json::from_slice::<Config>(&bytes).ok())
      .unwrap_or_default();
   // Settings are saved per theme file, so a shader set by quick CSS alone
   // keeps its defaults.
   params::set_values(
      config
         .active
         .as_ref()
         .and_then(|file| config.settings.remove(file))
         .unwrap_or_default(),
   );
   let dir = themes_dir(home);
   let file = config
      .active
      .as_deref()
      .filter(|file| valid_theme_file(file))
      .map(|file| dir.join(file));
   let stamp = file
      .as_deref()
      .and_then(|path| fs::metadata(path).ok())
      .and_then(|meta| Some((meta.len(), meta.modified().ok()?)));
   let now = Seen {
      active:    config.active.clone(),
      quick_css: config.quick_css.clone(),
      file:      stamp,
   };
   if seen.as_ref() == Some(&now) {
      return;
   }
   *seen = Some(now);
   let theme = config
      .active
      .as_deref()
      .and_then(|file| {
         read_theme(&dir, file)
            .inspect_err(|err| warn!("theme shader: {err}"))
            .ok()
      })
      .unwrap_or_default();
   let mut theme = if config.quick_css.trim().is_empty() {
      theme
   } else {
      theme.merge(css::parse_css(&config.quick_css))
   };
   for name in theme.unread_images() {
      warn!(
         "theme shader: the shader never reads @image {name} (sunbird_image_{name}), quote file \
          names with spaces"
      );
   }
   if let Some(shader) = theme.shader.as_mut() {
      shader.params = params::types(&theme.params);
   }
   params::set_params(if theme.shader.is_some() {
      &theme.params
   } else {
      &[]
   });
   background::set(
      theme.shader.as_ref(),
      theme.resolution.unwrap_or(100),
      theme.image.as_deref(),
      &theme.images,
      theme.fallback(),
      theme.backdrop.unwrap_or_default(),
   );
}

/// Whether `file` is a plain `.theme.css` or `.theme.json` name, as Sunbird's
/// `valid_theme_file` checks.
fn valid_theme_file(file: &str) -> bool {
   let lower = file.to_ascii_lowercase();
   let stem = lower
      .strip_suffix(".theme.css")
      .or_else(|| lower.strip_suffix(".theme.json"));
   !(file.contains(['/', '\\', ':', '\0']) || file.starts_with('.') || file.contains(".."))
      && stem.is_some_and(|stem| !stem.is_empty())
}

/// Reads theme `file` in `dir`, refusing paths that lead out of it.
fn read_theme(dir: &Path, file: &str) -> Result<Theme, String> {
   if !valid_theme_file(file) {
      return Err(format!("invalid theme file {file}"));
   }
   let canonical_dir = fs::canonicalize(dir).map_err(|err| format!("reading themes: {err}"))?;
   let path = fs::canonicalize(dir.join(file)).map_err(|_| format!("no theme {file}"))?;
   let len = fs::metadata(&path).map_or(0, |meta| meta.len());
   if !path.starts_with(&canonical_dir) || !path.is_file() || len > MAX_THEME_BYTES {
      return Err(format!("no theme {file} to read"));
   }
   let text = fs::read_to_string(&path).map_err(|err| format!("reading {file}: {err}"))?;
   if file.to_ascii_lowercase().ends_with(".theme.json") {
      css::parse_json(&text)
   } else {
      Ok(css::parse_css(&text))
   }
}

#[cfg(test)]
mod tests {
   use super::*;

   #[test]
   fn theme_files_stay_plain_names() {
      assert!(valid_theme_file("Glow.theme.css"));
      assert!(valid_theme_file("j.THEME.JSON"));
      for bad in [
         "../x.theme.css",
         "a/b.theme.css",
         "C:x.theme.css",
         ".theme.css",
         "x.css",
         ".hidden.theme.css",
      ] {
         assert!(!valid_theme_file(bad), "{bad}");
      }
   }
}
