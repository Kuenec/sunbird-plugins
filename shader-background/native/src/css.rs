//! What this library reads of a theme: its `@shader background { ... }`, the
//! `@resolution`, `@image`, `@backdrop`, `@mode` and `@param` header tags, and
//! enough of its custom properties for the opaque base color. `@shader`
//! extraction and the tag parsing are Sunbird's `phoenix-themes` (PR 395) as
//! written.
//!
//! Custom properties are read from top-level rules only: `:root`, `html` and
//! `body` count for both modes, `.theme-dark`, `.theme-darker` and
//! `.theme-midnight` for dark, and `.theme-light` for light. Rules inside
//! `@media` and other at-rules are skipped. A value may be a hex or `rgb()`
//! color, or `var()` of another custom property read here.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::params::{
   self,
   Param,
   Ty,
};

/// WGSL source a theme draws with.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShaderSource {
   pub code: String,
   /// 1-based line of the theme file that `code`'s first line sits on (1 for
   /// `.theme.json`), so errors point at the theme's own lines.
   pub line:   u32,
   /// The theme's `@param` tags the code reads as `sunbird.param`.
   pub params: Vec<(String, Ty)>,
   /// Where each picture the code reads sits in the one the GPU gets, once
   /// they're loaded. Empty while the theme names a single picture, which is
   /// then the whole texture.
   pub images: Vec<Placed>,
}

/// Where one of a theme's pictures sits in the picture the GPU gets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placed {
   /// What its `@image` tag names it, empty for the unnamed one.
   pub name: String,
   /// Left, top, width and height, in pixels.
   pub rect: [u32; 4],
}

/// The most named pictures a theme reads.
pub const MAX_IMAGES: usize = 8;

/// What shows through where a background shader returns an alpha below 1:
/// the desktop as it is, or blurred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backdrop {
   #[default]
   Clear,
   Blur,
}

/// Whether a theme or block targets Discord's dark or light mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
   Dark,
   Light,
}

/// What this library reads of one theme file or quick CSS.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Theme {
   pub shader:     Option<ShaderSource>,
   pub resolution: Option<u8>,
   pub image:      Option<String>,
   /// The pictures `@image <name> <file>` adds, read as
   /// `sunbird_image_<name>`, in the order the theme names them.
   pub images:     Vec<(String, String)>,
   pub backdrop:   Option<Backdrop>,
   pub mode:       Option<Mode>,
   pub params:     Vec<Param>,
   pub root:       BTreeMap<String, String>,
   pub dark:       BTreeMap<String, String>,
   pub light:      BTreeMap<String, String>,
}

/// Discord's dark mode base when a theme names none, and light mode's.
const DARK_INK: [u8; 3] = [17, 18, 20];
const WHITE: [u8; 3] = [255, 255, 255];

impl Theme {
   /// Takes what `overlay` sets over this, as quick CSS does over the theme.
   #[must_use]
   pub fn merge(mut self, overlay: Self) -> Self {
      if overlay.shader.is_some() {
         self.shader = overlay.shader;
      }
      self.resolution = overlay.resolution.or(self.resolution);
      if overlay.image.is_some() {
         self.image = overlay.image;
      }
      if !overlay.images.is_empty() {
         self.images = overlay.images;
      }
      self.backdrop = overlay.backdrop.or(self.backdrop);
      self.mode = overlay.mode.or(self.mode);
      // Sunbird neither shows nor saves settings for quick CSS's `@param`
      // tags, so the theme's stay.
      self.root.extend(overlay.root);
      self.dark.extend(overlay.dark);
      self.light.extend(overlay.light);
      self
   }

   /// The named pictures the shader never reads, which usually means a file
   /// name with spaces lost its quotes: `@image my wallpaper.png` names `my`.
   pub fn unread_images(&self) -> impl Iterator<Item = &str> {
      let code = self.shader.as_ref().map(|shader| shader.code.as_str());
      self
         .images
         .iter()
         .map(|(name, _)| name.as_str())
         .filter(move |name| {
            code.is_some_and(|code| {
               !reads(code, &format!("sunbird_image_{name}"))
                  && !reads(code, &format!("sunbird_cover_{name}"))
            })
         })
   }

   /// The opaque clear standing in for a shader that can't draw: the theme's
   /// `background-base-lowest` (or the tertiary background Sunbird derives it
   /// from), else Discord's own base, in the theme's `@mode` (dark when it
   /// names none).
   #[must_use]
   pub fn fallback(&self) -> [f32; 4] {
      const NAMES: [&str; 4] = [
         "--background-base-lowest",
         "--bg-tertiary",
         "--background-tertiary",
         "--bg-base-tertiary",
      ];
      let mode = self.mode.unwrap_or(Mode::Dark);
      let scoped = match mode {
         Mode::Dark => &self.dark,
         Mode::Light => &self.light,
      };
      let lookup = |name: &str| scoped.get(name).or_else(|| self.root.get(name));
      let base = NAMES
         .iter()
         .find_map(|name| resolve(lookup(name)?, &lookup))
         .unwrap_or(match mode {
            Mode::Dark => DARK_INK,
            Mode::Light => WHITE,
         });
      [
         f32::from(base[0]) / 255.0,
         f32::from(base[1]) / 255.0,
         f32::from(base[2]) / 255.0,
         1.0,
      ]
   }
}

/// `value` as a color, following `var()`s through `lookup` a few deep.
fn resolve<'a>(value: &'a str, lookup: &impl Fn(&str) -> Option<&'a String>) -> Option<[u8; 3]> {
   let mut value = value.trim();
   for _ in 0..8 {
      let Some(inner) = value
         .strip_prefix("var(")
         .and_then(|rest| rest.strip_suffix(')'))
      else {
         return parse_color(value);
      };
      let (name, default) = inner
         .split_once(',')
         .map_or((inner, None), |(name, default)| (name, Some(default)));
      value = match lookup(name.trim()) {
         Some(found) => found.trim(),
         None => default?.trim(),
      };
   }
   None
}

/// A hex, `rgb()` or `rgba()` color, alpha dropped.
fn parse_color(raw: &str) -> Option<[u8; 3]> {
   let lower = raw.trim().to_ascii_lowercase();
   if let Some(hex) = lower.strip_prefix('#') {
      let digits = match hex.len() {
         3 | 4 => hex.chars().take(3).flat_map(|c| [c, c]).collect(),
         6 | 8 => hex[..6].to_owned(),
         _ => return None,
      };
      let [_, r, g, b] = u32::from_str_radix(&digits, 16).ok()?.to_be_bytes();
      return Some([r, g, b]);
   }
   let args = lower
      .strip_prefix("rgba(")
      .or_else(|| lower.strip_prefix("rgb("))?
      .strip_suffix(')')?;
   let mut channels = args
      .split(|c: char| c == ',' || c == '/' || c.is_ascii_whitespace())
      .filter(|part| !part.is_empty())
      .map(|part| {
         let value = part.trim_end_matches('%').parse::<f32>().ok()?;
         let scaled = if part.ends_with('%') {
            value / 100.0 * 255.0
         } else {
            value
         };
         // Clamped to a byte's range first.
         #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to 0..=255"
         )]
         Some(scaled.round().clamp(0.0, 255.0) as u8)
      });
   Some([channels.next()??, channels.next()??, channels.next()??])
}

/// Reads a `.theme.css` file or quick CSS.
#[must_use]
pub fn parse_css(css: &str) -> Theme {
   let (css, background) = extract(css);
   let (clean, mut theme) = strip_comments_and_meta(&css);
   theme.shader = background;
   read_rules(&clean, &mut theme);
   theme
}

/// The `.theme.json` fields this library reads.
#[derive(Deserialize)]
struct Manifest {
   #[serde(default)]
   mode:         Option<Mode>,
   #[serde(default)]
   backdrop:     Option<Backdrop>,
   #[serde(default)]
   resolution:   Option<f32>,
   #[serde(default)]
   image:        Option<String>,
   /// Named pictures, name to file or `data:` URL.
   #[serde(default)]
   images:       BTreeMap<String, String>,
   /// Read one by one, so a param the library can't read is the only thing
   /// left out.
   #[serde(default)]
   params:       Vec<serde_json::Value>,
   #[serde(default)]
   tokens:       BTreeMap<String, String>,
   #[serde(default)]
   dark_tokens:  BTreeMap<String, String>,
   #[serde(default)]
   light_tokens: BTreeMap<String, String>,
   #[serde(default)]
   shaders:      Shaders,
}

#[derive(Default, Deserialize)]
struct Shaders {
   #[serde(default)]
   background: Option<String>,
}

/// Reads a `.theme.json` file.
pub fn parse_json(json: &str) -> Result<Theme, String> {
   let manifest =
      serde_json::from_str::<Manifest>(json).map_err(|err| format!("reading the theme: {err}"))?;
   // Keys come with or without their leading `--`.
   let normalize = |map: BTreeMap<String, String>| {
      map.into_iter()
         .map(|(key, value)| {
            let key = key.trim().to_ascii_lowercase();
            let key = if key.starts_with("--") {
               key
            } else {
               format!("--{key}")
            };
            (key, value)
         })
         .collect()
   };
   Ok(Theme {
      shader:     manifest.shaders.background.map(|code| {
         ShaderSource {
            code,
            line: 1,
            params: Vec::new(),
            images: Vec::new(),
         }
      }),
      resolution: manifest
         .resolution
         .and_then(|percent| resolution_percent(f64::from(percent))),
      image:      manifest.image.as_deref().and_then(parse_image),
      images:     manifest
         .images
         .into_iter()
         .fold(Vec::new(), |mut all, (name, image)| {
            push_image(&mut all, &name, &image);
            all
         }),
      backdrop:   manifest.backdrop,
      mode:       manifest.mode,
      params:     manifest
         .params
         .into_iter()
         .fold(Vec::new(), |mut all, param| {
            match serde_json::from_value::<Param>(param) {
               Ok(param) => params::push(&mut all, param),
               Err(err) => warn!("theme shader: can't read a param: {err}"),
            }
            all
         }),
      root:       normalize(manifest.tokens),
      dark:       normalize(manifest.dark_tokens),
      light:      normalize(manifest.light_tokens),
   })
}

/// Which of [`Theme`]'s property maps a rule fills.
#[derive(Clone, Copy)]
enum Scope {
   Both,
   Dark,
   Light,
}

/// The scope of a top-level rule's selectors, `None` for a rule of
/// Discord's components.
fn scope_of(selectors: &str) -> Option<Scope> {
   let lower = selectors.to_ascii_lowercase();
   let any = |names: &[&str]| names.iter().any(|name| lower.contains(name));
   if any(&[".theme-dark", ".theme-darker", ".theme-midnight"]) {
      Some(Scope::Dark)
   } else if any(&[".theme-light"]) {
      Some(Scope::Light)
   } else if any(&[":root", "html", "body"]) {
      Some(Scope::Both)
   } else {
      None
   }
}

/// Reads `--name: value` declarations of the top-level rules in `css`, which
/// has no comments left.
fn read_rules(css: &str, theme: &mut Theme) {
   let bytes = css.as_bytes();
   let mut pos = 0;
   let mut selector_start = 0;
   while pos < bytes.len() {
      match bytes[pos] {
         quote @ (b'"' | b'\'') => {
            pos += 1;
            while pos < bytes.len() && bytes[pos] != quote {
               pos += if bytes[pos] == b'\\' { 2 } else { 1 };
            }
            pos += 1;
         },
         b';' | b'}' => {
            pos += 1;
            selector_start = pos;
         },
         b'{' => {
            let selectors = css.get(selector_start..pos).unwrap_or("").trim();
            let end = block_end(bytes, pos + 1);
            let body = css.get(pos + 1..end).unwrap_or("");
            let scope = if selectors.starts_with('@') {
               None
            } else {
               scope_of(selectors)
            };
            if let Some(scope) = scope {
               let out = match scope {
                  Scope::Both => &mut theme.root,
                  Scope::Dark => &mut theme.dark,
                  Scope::Light => &mut theme.light,
               };
               read_declarations(body, out);
            }
            pos = end + 1;
            selector_start = pos;
         },
         _ => pos += 1,
      }
   }
}

/// Index of the `}` closing the block whose body starts at `from`, or the end
/// of `bytes`.
const fn block_end(bytes: &[u8], from: usize) -> usize {
   let mut depth = 1_usize;
   let mut pos = from;
   while pos < bytes.len() {
      match bytes[pos] {
         quote @ (b'"' | b'\'') => {
            pos += 1;
            while pos < bytes.len() && bytes[pos] != quote {
               pos += if bytes[pos] == b'\\' { 2 } else { 1 };
            }
         },
         b'{' => depth += 1,
         b'}' => {
            depth -= 1;
            if depth == 0 {
               return pos;
            }
         },
         _ => {},
      }
      pos += 1;
   }
   bytes.len()
}

fn read_declarations(body: &str, out: &mut BTreeMap<String, String>) {
   for declaration in body.split(';') {
      let Some((name, value)) = declaration.split_once(':') else {
         continue;
      };
      let name = name.trim();
      if !name.starts_with("--") {
         continue;
      }
      let value = value.trim();
      let value = value
         .strip_suffix("!important")
         .map_or(value, str::trim_end);
      out.insert(name.to_ascii_lowercase(), value.to_owned());
   }
}

/// Strips `/* ... */` comments while reading the `@mode`, `@backdrop`,
/// `@resolution`, `@image` and `@param` tags.
fn strip_comments_and_meta(css: &str) -> (String, Theme) {
   let mut clean = String::with_capacity(css.len());
   let mut meta = Theme::default();
   let mut rest = css;
   while let Some(start) = rest.find("/*") {
      clean.push_str(&rest[..start]);
      let Some(len) = rest[start + 2..].find("*/") else {
         return (clean, meta);
      };
      let comment = &rest[start + 2..start + 2 + len];
      for raw_line in comment.lines() {
         let line = raw_line.trim().trim_start_matches('*').trim();
         let Some(tagged) = line.strip_prefix('@') else {
            continue;
         };
         let (tag, value) = tagged
            .split_once(|c: char| c.is_ascii_whitespace())
            .unwrap_or((tagged, ""));
         let value = value.trim();
         if value.is_empty() {
            continue;
         }
         match tag.to_ascii_lowercase().as_str() {
            "mode" if meta.mode.is_none() => {
               meta.mode = match value.to_ascii_lowercase().as_str() {
                  "dark" => Some(Mode::Dark),
                  "light" => Some(Mode::Light),
                  _ => None,
               };
            },
            "backdrop" if meta.backdrop.is_none() => {
               meta.backdrop = match value.to_ascii_lowercase().as_str() {
                  "clear" => Some(Backdrop::Clear),
                  "blur" => Some(Backdrop::Blur),
                  _ => None,
               };
            },
            "resolution" if meta.resolution.is_none() => {
               meta.resolution = parse_resolution(value);
            },
            "image" => {
               match image_tag(value) {
                  Some((Some(name), image)) => push_image(&mut meta.images, name, image),
                  Some((None, image)) if meta.image.is_none() => meta.image = parse_image(image),
                  Some((None, _)) => {},
                  None => {
                     warn!("theme shader: can't read @image {value}, quote file names with spaces");
                  },
               }
            },
            "param" => {
               match params::parse(value) {
                  Some(param) => params::push(&mut meta.params, param),
                  None => warn!("theme shader: can't read @param {value}"),
               }
            },
            _ => {},
         }
      }
      rest = &rest[start + 2 + len + 2..];
   }
   clean.push_str(rest);
   (clean, meta)
}

/// Reads `@resolution` as a percent of the window's size, with or without
/// the `%`.
fn parse_resolution(value: &str) -> Option<u8> {
   resolution_percent(value.trim().trim_end_matches('%').trim_end().parse().ok()?)
}

/// Rounds a resolution percent and keeps it between 25 and 100, or gives
/// `None` below 1.
#[expect(
   clippy::cast_possible_truncation,
   clippy::cast_sign_loss,
   reason = "the percent is clamped to 25..=100 first"
)]
fn resolution_percent(percent: f64) -> Option<u8> {
   (percent >= 1.0).then(|| percent.round().clamp(25.0, 100.0) as u8)
}

/// Splits `@image [name] <file>` into its name, if any, and file. The file
/// is `url(...)`, a quoted string or one bare word, as CSS writes one, so a
/// file name with spaces needs quotes, and `None` means it had none.
fn image_tag(value: &str) -> Option<(Option<&str>, &str)> {
   let value = value.trim();
   let (name, file) = match value.split_once(|c: char| c.is_ascii_whitespace()) {
      Some((name, file)) if params::word(name) => (Some(name), file.trim()),
      _ => (None, value),
   };
   let inner = file
      .strip_prefix("url(")
      .and_then(|inner| inner.strip_suffix(')'))
      .map_or(file, str::trim);
   let quoted = ['"', '\'']
      .into_iter()
      .any(|quote| inner.len() >= 2 && inner.starts_with(quote) && inner.ends_with(quote));
   (quoted || !inner.contains(|c: char| c.is_ascii_whitespace())).then_some((name, file))
}

/// Whether `code` reads `ident` or `ident_size` as a whole name.
fn reads(code: &str, ident: &str) -> bool {
   code.match_indices(ident).any(|(at, _)| {
      let rest = &code[at + ident.len()..];
      let rest = rest.strip_prefix("_size").unwrap_or(rest);
      !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
   })
}

/// Adds the picture `image` names as `name`, unless the name can't be read
/// as `sunbird_image_<name>`, is taken, or there are enough.
fn push_image(images: &mut Vec<(String, String)>, name: &str, image: &str) {
   // The prelude's own functions are `sunbird_image_size`, `_texel` and
   // `_texture`, and each name gets a `sunbird_image_<name>_size`.
   let readable = params::word(name)
      && name.len() <= 32
      && !name.starts_with("__")
      && !matches!(name, "size" | "texel" | "texture")
      && !name.ends_with("_size");
   let Some(image) = parse_image(image).filter(|_| readable) else {
      warn!("theme shader: can't read @image {name}");
      return;
   };
   if images.iter().any(|(taken, _)| taken == name) {
      warn!("theme shader: @image {name} is named twice, the first one counts");
   } else if images.len() >= MAX_IMAGES {
      warn!("theme shader: more than {MAX_IMAGES} named @image tags, {name} left out");
   } else {
      images.push((name.to_owned(), image));
   }
}

/// Reads `@image` as a file name or a `data:` URL, bare, quoted or in
/// `url(...)` as CSS writes it.
fn parse_image(value: &str) -> Option<String> {
   let value = value.trim();
   let value = value
      .strip_prefix("url(")
      .and_then(|inner| inner.strip_suffix(')'))
      .unwrap_or(value)
      .trim();
   let value = ['"', '\'']
      .into_iter()
      .find_map(|quote| value.strip_prefix(quote)?.strip_suffix(quote))
      .unwrap_or(value)
      .trim();
   (!value.is_empty()).then(|| value.to_owned())
}

/// Splits the top-level `@shader` blocks off `css`, returning the stylesheet
/// without them and the last `@shader background`. A later block of the
/// same name wins, like a CSS declaration, and blocks of unknown names are
/// dropped.
#[must_use]
pub fn extract(css: &str) -> (String, Option<ShaderSource>) {
   let bytes = css.as_bytes();
   let mut out = String::with_capacity(css.len());
   let mut background = None;
   let mut copied = 0;
   let mut depth = 0usize;
   // Whether a rule can start here, the only place `@shader` is one.
   let mut starts = true;
   // Past a byte order mark (3 bytes), which starts the sheet, not a rule.
   let mut pos = if css.starts_with('\u{feff}') { 3 } else { 0 };
   // The line `counted` sits on, counted on the way so that many blocks
   // don't count from the start each.
   let (mut counted, mut line) = (0, 1_usize);
   while pos < bytes.len() {
      match bytes[pos] {
         b'/' if bytes.get(pos + 1) == Some(&b'*') => {
            pos = css[pos + 2..]
               .find("*/")
               .map_or(bytes.len(), |end| pos + 2 + end + 2);
         },
         quote @ (b'"' | b'\'') => {
            starts = false;
            pos += 1;
            while pos < bytes.len() && bytes[pos] != quote {
               pos += if bytes[pos] == b'\\' { 2 } else { 1 };
            }
            pos += 1;
         },
         // An escaped character is part of a name, never a brace or `@`.
         b'\\' => {
            starts = false;
            pos += 2;
         },
         b'{' => {
            depth += 1;
            starts = true;
            pos += 1;
         },
         b'}' => {
            depth = depth.saturating_sub(1);
            starts = true;
            pos += 1;
         },
         b';' => {
            starts = true;
            pos += 1;
         },
         b'@' if depth == 0 && starts => {
            let Some((name, open)) = shader_header(css, pos) else {
               starts = false;
               pos += 1;
               continue;
            };
            let close = wgsl_block_end(bytes, open + 1);
            line += css[counted..open].matches('\n').count();
            counted = open;
            let source = ShaderSource {
               code:   css[open + 1..close].to_owned(),
               line:   u32::try_from(line).unwrap_or(u32::MAX),
               params: Vec::new(),
               images: Vec::new(),
            };
            if name.eq_ignore_ascii_case("background") {
               background = Some(source);
            }
            out.push_str(&css[copied..pos]);
            pos = (close + 1).min(bytes.len());
            copied = pos;
         },
         byte => {
            starts &= byte.is_ascii_whitespace();
            pos = unquoted_url_end(css, pos).unwrap_or(pos + 1);
         },
      }
   }
   out.push_str(&css[copied.min(css.len())..]);
   (out, background)
}

/// Past the `)` of an unquoted `url(` at `at`, whose address CSS reads up to
/// that `)`, braces and all.
fn unquoted_url_end(css: &str, at: usize) -> Option<usize> {
   let bytes = css.as_bytes();
   let name = |byte: &u8| {
      byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'\\') || !byte.is_ascii()
   };
   let in_name = at > 0 && bytes.get(at - 1).is_some_and(name);
   if in_name || !css.get(at..at + 4)?.eq_ignore_ascii_case("url(") {
      return None;
   }
   let mut pos = at + 4;
   while bytes.get(pos).is_some_and(u8::is_ascii_whitespace) {
      pos += 1;
   }
   if matches!(bytes.get(pos), Some(b'"' | b'\'')) {
      return None;
   }
   while let Some(&byte) = bytes.get(pos) {
      match byte {
         b')' => return Some(pos + 1),
         b'\\' => pos += 2,
         _ => pos += 1,
      }
   }
   Some(bytes.len())
}

/// Reads `@shader <name> {` at `at`, returning the name and the index of `{`.
fn shader_header(css: &str, at: usize) -> Option<(&str, usize)> {
   let rest = &css[at..];
   let keyword = rest.get(..7)?;
   if !keyword.eq_ignore_ascii_case("@shader") {
      return None;
   }
   let after = &rest[7..];
   let name_start = css_space(after);
   if name_start == 0 {
      return None;
   }
   let name_len = after[name_start..]
      .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
      .unwrap_or(after.len() - name_start);
   if name_len == 0 {
      return None;
   }
   let name = &after[name_start..name_start + name_len];
   let tail = &after[name_start + name_len..];
   let brace = css_space(tail);
   (tail.as_bytes().get(brace) == Some(&b'{'))
      .then(|| (name, at + 7 + name_start + name_len + brace))
}

/// How many bytes of whitespace and `/* */` comments `text` starts with,
/// which CSS reads as space between the header's words.
fn css_space(text: &str) -> usize {
   let mut rest = text;
   loop {
      let trimmed = rest.trim_start();
      let Some(comment) = trimmed.strip_prefix("/*") else {
         return text.len() - trimmed.len();
      };
      rest = comment.find("*/").map_or("", |end| &comment[end + 2..]);
   }
}

/// Index of the `}` closing a WGSL block whose body starts at `from`, skipping
/// `//` and nested `/* */` comments, or the end of `bytes` when unclosed.
fn wgsl_block_end(bytes: &[u8], from: usize) -> usize {
   let mut depth = 1usize;
   let mut pos = from;
   while pos < bytes.len() {
      match (bytes[pos], bytes.get(pos + 1)) {
         (b'/', Some(b'/')) => {
            while pos < bytes.len() && !line_break(&bytes[pos..]) {
               pos += 1;
            }
         },
         (b'/', Some(b'*')) => {
            let mut nested = 1usize;
            pos += 2;
            while pos < bytes.len() && nested > 0 {
               match (bytes[pos], bytes.get(pos + 1)) {
                  (b'/', Some(b'*')) => {
                     nested += 1;
                     pos += 2;
                  },
                  (b'*', Some(b'/')) => {
                     nested -= 1;
                     pos += 2;
                  },
                  _ => pos += 1,
               }
            }
         },
         (b'{', _) => {
            depth += 1;
            pos += 1;
         },
         (b'}', _) => {
            depth -= 1;
            if depth == 0 {
               return pos;
            }
            pos += 1;
         },
         _ => pos += 1,
      }
   }
   bytes.len()
}

/// Whether `bytes` starts with a line break as WGSL counts them, which ends a
/// `//` comment.
const fn line_break(bytes: &[u8]) -> bool {
   matches!(
      bytes,
      [b'\n' | b'\r' | 0x0B | 0x0C, ..] | [0xC2, 0x85, ..] | [0xE2, 0x80, 0xA8 | 0xA9, ..]
   )
}

#[cfg(test)]
mod tests {
   use super::*;

   #[test]
   fn cuts_the_background_block_out_of_the_stylesheet() {
      let css = "/* @name Glow */\n:root { --accent: #f00; }\n@shader background {\n  // it's { \
                 unbalanced\n  /* nested /* } */ */\n  @fragment fn main() -> @location(0) vec4f \
                 { return vec4f(1.0); }\n}\n.theme-dark { --bg-1: #000; }\n";
      let (rest, background) = extract(css);
      assert_eq!(
         rest,
         "/* @name Glow */\n:root { --accent: #f00; }\n\n.theme-dark { --bg-1: #000; }\n"
      );
      let background = background.expect("background shader");
      assert_eq!(background.line, 3);
      assert!(background.code.starts_with("\n  // it's { unbalanced"));
      assert!(background.code.ends_with("vec4f(1.0); }\n"));
   }

   #[test]
   fn ignores_shader_text_in_comments_strings_and_blocks() {
      let css = "/* @shader background { } */ :root { --x: '@shader background {'; }\n@media \
                 (prefers-color-scheme: dark) { @shader background { } }";
      let (rest, background) = extract(css);
      assert_eq!(rest, css);
      assert!(background.is_none());
   }

   #[test]
   fn escaped_braces_and_unquoted_urls_stay_css() {
      let (rest, background) = extract(".\\{ { color: red; }\n@shader background {code}");
      assert_eq!(rest, ".\\{ { color: red; }\n");
      assert_eq!(background.expect("background").code, "code");
      let css = ":root { --cover: url(images/{cover.png); }\n";
      let (rest, background) = extract(&format!("{css}@shader background {{code}}"));
      assert_eq!(rest, css);
      assert_eq!(background.expect("background").code, "code");
   }

   #[test]
   fn later_blocks_win_and_unknown_names_are_dropped() {
      let (rest, background) =
         extract("@SHADER background { first }\n@shader overlay { x }\n@shader background{second}");
      assert_eq!(rest, "\n\n");
      assert_eq!(background.expect("background").code, "second");
   }

   #[test]
   fn reads_the_header_tags() {
      let theme = parse_css(
         "/**\n * @name H\n * @resolution 50%\n * @backdrop Blur\n * @image url('forest.jpg')\n * \
          @mode light\n */\n:root {}",
      );
      assert_eq!(theme.resolution, Some(50));
      assert_eq!(theme.backdrop, Some(Backdrop::Blur));
      assert_eq!(theme.image.as_deref(), Some("forest.jpg"));
      assert!(theme.images.is_empty());
      assert_eq!(theme.mode, Some(Mode::Light));
      let css = |text: &str| parse_css(text).resolution;
      let names = |text: &str| {
         parse_css(text)
            .params
            .into_iter()
            .map(|param| param.name)
            .collect::<Vec<_>>()
      };
      assert_eq!(
         names(
            "/**
 * @param speed number 1 Speed
 * @param glow color #fff
 * @param                 speed switch on
 * @param bad number
 */"
         ),
         ["speed", "glow"]
      );
      assert_eq!(css("/* @resolution 5% */"), Some(25));
      assert_eq!(css("/* @resolution 300% */"), Some(100));
      assert_eq!(css("/* @resolution low */"), None);
      assert_eq!(parse_css("/* @backdrop frosted */").backdrop, None);
   }

   #[test]
   fn reads_named_pictures() {
      let theme = parse_css(
         "/**
 * @image sky.png
 * @image clouds \"soft clouds.png\"
 * @image moon url(moon.jpg)
 * @image clouds other.png
 * @image size big.png
 * @image moon_size m.png
 * @image 2d flat.png
 * @image later.png
 */",
      );
      assert_eq!(theme.image.as_deref(), Some("sky.png"));
      assert_eq!(theme.images, [
         ("clouds".to_owned(), "soft clouds.png".to_owned()),
         ("moon".to_owned(), "moon.jpg".to_owned()),
      ]);
      let many = (0..=MAX_IMAGES)
         .map(|i| format!(" * @image p{i} p{i}.png\n"))
         .collect::<String>();
      assert_eq!(parse_css(&format!("/*\n{many}*/")).images.len(), MAX_IMAGES);
      let json = parse_json(r#"{ "images": { "moon": "moon.png", "size": "x.png" } }"#)
         .expect("json theme");
      assert_eq!(json.images, [("moon".to_owned(), "moon.png".to_owned())]);
      // A file name with spaces needs quotes, as in CSS.
      for unquoted in [
         "forest at night.jpg",
         "url(forest at night.jpg)",
         "a b c d.png",
      ] {
         let spaced = parse_css(&format!("/* @image {unquoted} */"));
         assert!(
            spaced.image.is_none() && spaced.images.is_empty(),
            "{unquoted}"
         );
      }
      let quoted = parse_css("/* @image \"forest at night.jpg\" */");
      assert_eq!(quoted.image.as_deref(), Some("forest at night.jpg"));
      let wrapped = parse_css("/* @image url( 'night sky.jpg' ) */");
      assert_eq!(wrapped.image.as_deref(), Some("night sky.jpg"));
      let stars = parse_css("/* @image stars stars.png */");
      assert_eq!(stars.images, [("stars".to_owned(), "stars.png".to_owned())]);
      let named = parse_css("/* @image forest url('night sky.jpg') */");
      assert_eq!(named.images, [(
         "forest".to_owned(),
         "night sky.jpg".to_owned()
      )]);
   }

   #[test]
   fn names_the_pictures_the_shader_never_reads() {
      let theme = parse_css(
         "/**
 * @image my wallpaper.png
 * @image moon moon.png
 * @image stars stars.png
 * @image grass grass.png
 */
@shader background {
   let m = sunbird_image_moon(p);
   let s = sunbird_image_stars_size();
   let g = sunbird_cover_grass(p);
   let n = sunbird_image_mylar(p);
}",
      );
      assert_eq!(theme.unread_images().collect::<Vec<_>>(), ["my"]);
      // Without a shader nothing reads them, and nothing is worth a warning.
      assert_eq!(
         parse_css("/* @image my wallpaper.png */")
            .unread_images()
            .count(),
         0
      );
   }

   #[test]
   fn the_fallback_is_the_lowest_background_made_opaque() {
      let theme = parse_css(
         ":root { --base: rgb(51 102 0 / 50%); --background-base-lowest: var(--base); }\n@media \
          (x) { :root { --background-base-lowest: #fff; } }\n@shader background { fn f() {} }",
      );
      assert!(theme.shader.is_some());
      assert_eq!(theme.fallback(), [0.2, 0.4, 0.0, 1.0]);
      let dark = parse_css(
         ":root { --bg-tertiary: #ffffff; }\n.theme-dark { --bg-tertiary: #336600 !important; }",
      );
      assert_eq!(dark.fallback(), [0.2, 0.4, 0.0, 1.0]);
      let plain = parse_css(":root { --other: #fff; }").fallback();
      assert_eq!(plain, [17.0 / 255.0, 18.0 / 255.0, 20.0 / 255.0, 1.0]);
   }

   #[test]
   fn quick_css_goes_over_the_theme() {
      let theme = parse_css("/* @resolution 50% */ @shader background { a }");
      let quick = parse_css("/* @image b.png */ @shader background { b }");
      let merged = theme.merge(quick);
      assert_eq!(merged.shader.map(|s| s.code), Some(" b ".to_owned()));
      assert_eq!(merged.resolution, Some(50));
      assert_eq!(merged.image.as_deref(), Some("b.png"));
   }

   #[test]
   fn quick_css_keeps_the_themes_params() {
      let theme = parse_css("/* @param glow color #ff0000 */");
      let quick = parse_css("/* @param speed number 1 */");
      let merged = theme.clone().merge(quick);
      assert_eq!(merged.params, theme.params);
      assert_eq!(merged.params.len(), 1);
   }

   #[test]
   fn json_themes_carry_a_shader() {
      let theme = parse_json(
         r##"{ "name": "J", "resolution": 50.6, "backdrop": "blur", "dark_tokens": {
            "background-base-lowest": "#336600" }, "shaders": { "background": "x" },
            "params": [{ "name": "glow", "kind": "color", "default": "#336600" },
            { "name": "fog", "kind": "slider" }] }"##,
      )
      .expect("json theme");
      assert_eq!(
         theme.shader,
         Some(ShaderSource {
            code:   "x".to_owned(),
            line:   1,
            params: Vec::new(),
            images: Vec::new(),
         })
      );
      assert_eq!(theme.params, vec![Param {
         name: "glow".to_owned(),
         kind: params::Kind::Color {
            default: [0x33, 0x66, 0],
         },
      }]);
      assert_eq!(theme.resolution, Some(51));
      assert_eq!(theme.backdrop, Some(Backdrop::Blur));
      assert_eq!(theme.fallback(), [0.2, 0.4, 0.0, 1.0]);
   }
}
