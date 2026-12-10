//! Settings a theme gives its shader with `@param` header tags, and what
//! Sunbird's Themes tab saved for them in `themes.json`.
//!
//! ```text
//! @param speed number 1 0.25..4 Speed
//! @param glow color #ff7a3c Glow
//! @param trails switch on Trails
//! @param mood select calm|wild Mood
//! ```
//!
//! The shader reads them as `sunbird.param.<name>`: a number as `f32`, a
//! color as `vec3f` (0 to 1), a switch as `f32` (1 on, 0 off) and a select
//! as the `u32` index of the picked option, the first by default. They fill
//! [`Block`], after the fields every shader gets, laid out as WGSL lays out a
//! uniform struct.

use std::{
   collections::BTreeMap,
   fmt::Write as _,
   sync::{
      PoisonError,
      RwLock,
   },
};

use serde::{
   Deserialize,
   Serialize,
};

/// What the parameters fill in the uniforms: 16 `vec4f`, 256 bytes.
pub type Block = [[f32; 4]; 16];

/// Bytes [`Block`] holds.
const BLOCK_BYTES: usize = 256;
/// How many parameters a theme may give, and options a select may have.
const MAX_PARAMS: usize = 16;
const MAX_OPTIONS: usize = 16;
/// How long a name may be, so a generated struct stays readable.
const MAX_NAME: usize = 32;

/// One `@param` tag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Param {
   pub name:  String,
   #[serde(default)]
   pub label: String,
   #[serde(flatten)]
   pub kind:  Kind,
}

/// What a parameter holds, with its default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
   Number {
      default: f64,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      min:     Option<f64>,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      max:     Option<f64>,
   },
   Color {
      #[serde(with = "hex")]
      default: [u8; 3],
   },
   Switch {
      default: bool,
   },
   Select {
      options: Vec<String>,
   },
}

/// Parsed numbers are finite, so equality is total.
impl Eq for Kind {}
impl Eq for Param {}

/// The WGSL type a parameter is read as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
   F32,
   Vec3,
   U32,
}

impl Ty {
   const fn wgsl(self) -> &'static str {
      match self {
         Self::F32 => "f32",
         Self::Vec3 => "vec3f",
         Self::U32 => "u32",
      }
   }

   /// Alignment and size in a uniform struct, in bytes.
   const fn layout(self) -> (usize, usize) {
      match self {
         Self::F32 | Self::U32 => (4, 4),
         Self::Vec3 => (16, 12),
      }
   }
}

impl Kind {
   #[must_use]
   pub const fn ty(&self) -> Ty {
      match self {
         Self::Number { .. } | Self::Switch { .. } => Ty::F32,
         Self::Color { .. } => Ty::Vec3,
         Self::Select { .. } => Ty::U32,
      }
   }
}

/// Reads one `@param` tag's value: a name, a kind, the default (the options
/// of a select), a `min..max` range for a number, then the label.
#[must_use]
pub fn parse(value: &str) -> Option<Param> {
   let mut words = value.split_whitespace();
   let name = words.next().filter(|name| identifier(name))?.to_owned();
   let kind = words.next()?.to_ascii_lowercase();
   let first = words.next()?;
   let mut rest: Vec<&str> = words.collect();
   let kind = match kind.as_str() {
      "number" => {
         let default = finite(first)?;
         let range = rest
            .first()
            .and_then(|word| word.split_once(".."))
            .and_then(|(min, max)| Some((finite(min)?, finite(max)?)))
            .filter(|(min, max)| min < max);
         if range.is_some() {
            rest.remove(0);
         }
         let (min, max) = range.unzip();
         Kind::Number {
            default: within(default, min, max),
            min,
            max,
         }
      },
      "color" => {
         Kind::Color {
            default: parse_hex(first)?,
         }
      },
      "switch" => {
         Kind::Switch {
            default: match first.to_ascii_lowercase().as_str() {
               "on" | "true" => true,
               "off" | "false" => false,
               _ => return None,
            },
         }
      },
      "select" => {
         let options: Vec<String> = first
            .split('|')
            .filter(|option| !option.is_empty())
            .map(str::to_owned)
            .collect();
         if options.is_empty() || options.len() > MAX_OPTIONS {
            return None;
         }
         Kind::Select { options }
      },
      _ => return None,
   };
   let label = rest.join(" ");
   Some(Param {
      label: if label.is_empty() {
         name.clone()
      } else {
         label
      },
      name,
      kind,
   })
}

/// Adds `param` to `params` unless it breaks a rule `parse` keeps (a
/// `.theme.json` gives it unchecked), its name is taken or there are enough.
pub fn push(params: &mut Vec<Param>, param: Param) {
   let Some(param) = checked(param) else {
      return;
   };
   if params.len() >= MAX_PARAMS {
      warn!(
         "theme shader: more than {MAX_PARAMS} @param tags, {} left out",
         param.name
      );
   } else if params.iter().any(|known| known.name == param.name) {
      warn!(
         "theme shader: @param {} is given twice, the first one counts",
         param.name
      );
   } else {
      params.push(param);
   }
}

/// `param` as `parse` would give it, or None with a warning.
fn checked(mut param: Param) -> Option<Param> {
   if !identifier(&param.name) {
      warn!(
         "theme shader: @param {:?} isn't a name a shader can use",
         param.name
      );
      return None;
   }
   match &mut param.kind {
      Kind::Number { default, min, max } => {
         if !default.is_finite() {
            warn!("theme shader: @param {} has no default", param.name);
            return None;
         }
         if let (Some(low), Some(high)) = (*min, *max)
            && low >= high
         {
            warn!(
               "theme shader: @param {} has an empty range, so it has none",
               param.name
            );
            (*min, *max) = (None, None);
         }
         *default = within(*default, *min, *max);
      },
      Kind::Select { options } => {
         options.retain(|option| !option.is_empty());
         if options.is_empty() || options.len() > MAX_OPTIONS {
            warn!(
               "theme shader: @param {} needs 1 to {MAX_OPTIONS} options",
               param.name
            );
            return None;
         }
      },
      Kind::Color { .. } | Kind::Switch { .. } => {},
   }
   if param.label.trim().is_empty() {
      param.label.clone_from(&param.name);
   }
   Some(param)
}

/// `number` kept between `min` and `max`, either of which may be missing.
fn within(number: f64, min: Option<f64>, max: Option<f64>) -> f64 {
   let number = min.map_or(number, |min| number.max(min));
   max.map_or(number, |max| number.min(max))
}

/// WGSL's keywords and reserved words, sorted. naga refuses each as any
/// name, a struct member's too, so a param named one would break the whole
/// shader. From WGSL's keyword summary (2025-08-09 draft), as naga 30 lists
/// it.
const WGSL_RESERVED: [&str; 172] = [
   "NULL",
   "Self",
   "abstract",
   "active",
   "alias",
   "alignas",
   "alignof",
   "as",
   "asm",
   "asm_fragment",
   "async",
   "attribute",
   "auto",
   "await",
   "become",
   "break",
   "case",
   "cast",
   "catch",
   "class",
   "co_await",
   "co_return",
   "co_yield",
   "coherent",
   "column_major",
   "common",
   "compile",
   "compile_fragment",
   "concept",
   "const",
   "const_assert",
   "const_cast",
   "consteval",
   "constexpr",
   "constinit",
   "continue",
   "continuing",
   "crate",
   "debugger",
   "decltype",
   "default",
   "delete",
   "demote",
   "demote_to_helper",
   "diagnostic",
   "discard",
   "do",
   "dynamic_cast",
   "else",
   "enable",
   "enum",
   "explicit",
   "export",
   "extends",
   "extern",
   "external",
   "fallthrough",
   "false",
   "filter",
   "final",
   "finally",
   "fn",
   "for",
   "friend",
   "from",
   "fxgroup",
   "get",
   "goto",
   "groupshared",
   "highp",
   "if",
   "impl",
   "implements",
   "import",
   "inline",
   "instanceof",
   "interface",
   "layout",
   "let",
   "loop",
   "lowp",
   "macro",
   "macro_rules",
   "match",
   "mediump",
   "meta",
   "mod",
   "module",
   "move",
   "mut",
   "mutable",
   "namespace",
   "new",
   "nil",
   "noexcept",
   "noinline",
   "nointerpolation",
   "non_coherent",
   "noncoherent",
   "noperspective",
   "null",
   "nullptr",
   "of",
   "operator",
   "override",
   "package",
   "packoffset",
   "partition",
   "pass",
   "patch",
   "pixelfragment",
   "precise",
   "precision",
   "premerge",
   "priv",
   "protected",
   "pub",
   "public",
   "readonly",
   "ref",
   "regardless",
   "register",
   "reinterpret_cast",
   "require",
   "requires",
   "resource",
   "restrict",
   "return",
   "self",
   "set",
   "shared",
   "sizeof",
   "smooth",
   "snorm",
   "static",
   "static_assert",
   "static_cast",
   "std",
   "struct",
   "subroutine",
   "super",
   "switch",
   "target",
   "template",
   "this",
   "thread_local",
   "throw",
   "trait",
   "true",
   "try",
   "type",
   "typedef",
   "typeid",
   "typename",
   "typeof",
   "union",
   "unless",
   "unorm",
   "unsafe",
   "unsized",
   "use",
   "using",
   "var",
   "varying",
   "virtual",
   "volatile",
   "wgsl",
   "where",
   "while",
   "with",
   "writeonly",
   "yield",
];

/// A WGSL name, not a keyword, that can't clash with what the prelude
/// declares.
fn identifier(name: &str) -> bool {
   name.len() <= MAX_NAME
      && !name.starts_with("__")
      && word(name)
      && WGSL_RESERVED.binary_search(&name).is_err()
      && name != "_"
}

/// Letters, digits and underscores, not starting with a digit: what can
/// follow `sunbird_image_` in a name, keywords included.
pub fn word(name: &str) -> bool {
   let mut chars = name.chars();
   chars
      .next()
      .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
      && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn finite(word: &str) -> Option<f64> {
   word.parse::<f64>().ok().filter(|value| value.is_finite())
}

/// `#rgb` or `#rrggbb`.
fn parse_hex(word: &str) -> Option<[u8; 3]> {
   let hex = word.trim().strip_prefix('#')?;
   let digits: String = match hex.len() {
      3 => hex.chars().flat_map(|c| [c, c]).collect(),
      6 => hex.to_owned(),
      _ => return None,
   };
   if !digits.chars().all(|c| c.is_ascii_hexdigit()) {
      return None;
   }
   let [_, r, g, b] = u32::from_str_radix(&digits, 16).ok()?.to_be_bytes();
   Some([r, g, b])
}

mod hex {
   use serde::{
      Deserialize,
      Deserializer,
      Serializer,
   };

   pub fn serialize<S: Serializer>(color: &[u8; 3], out: S) -> Result<S::Ok, S::Error> {
      out.serialize_str(&format!(
         "#{:02x}{:02x}{:02x}",
         color[0], color[1], color[2]
      ))
   }

   pub fn deserialize<'de, D: Deserializer<'de>>(input: D) -> Result<[u8; 3], D::Error> {
      let text = String::deserialize(input)?;
      super::parse_hex(&text).ok_or_else(|| serde::de::Error::custom("not a #rrggbb color"))
   }
}

/// Where each parameter starts in [`Block`], in bytes, keeping those that
/// fit.
fn offsets(params: &[Param]) -> Vec<usize> {
   let mut out = Vec::with_capacity(params.len());
   let mut end = 0_usize;
   for param in params {
      let (align, size) = param.kind.ty().layout();
      let at = end.next_multiple_of(align);
      if at + size > BLOCK_BYTES {
         break;
      }
      out.push(at);
      end = at + size;
   }
   out
}

/// The WGSL struct `sunbird.param` is read as, empty without parameters.
#[must_use]
pub fn wgsl(params: &[(String, Ty)]) -> String {
   let mut out = String::new();
   if params.is_empty() {
      return out;
   }
   out.push_str("struct SunbirdParams {\n");
   for (name, ty) in params {
      let _ = writeln!(out, "   {name}: {},", ty.wgsl());
   }
   out.push_str("}\n");
   out
}

/// The names and types the shader is built with, for those that fit.
#[must_use]
pub fn types(params: &[Param]) -> Vec<(String, Ty)> {
   params
      .iter()
      .zip(offsets(params))
      .map(|(param, _)| (param.name.clone(), param.kind.ty()))
      .collect()
}

/// The active theme's parameters and the values picked for them.
#[derive(Default)]
struct State {
   params: Vec<Param>,
   values: BTreeMap<String, serde_json::Value>,
   block:  Block,
}

static STATE: RwLock<State> = RwLock::new(State {
   params: Vec::new(),
   values: BTreeMap::new(),
   block:  [[0.0; 4]; 16],
});

/// What the parameters fill in this frame's uniforms.
#[must_use]
pub fn block() -> Block {
   STATE.read().unwrap_or_else(PoisonError::into_inner).block
}

/// Follows the active theme's parameters, empty while it has no shader.
pub fn set_params(params: &[Param]) {
   let mut state = STATE.write().unwrap_or_else(PoisonError::into_inner);
   if state.params != params {
      state.params = params.to_vec();
      state.block = pack(&state.params, &state.values);
   }
}

/// Takes what Sunbird's Themes tab saved for the active theme's parameters,
/// by name. A parameter without a value that fits shows its default.
pub fn set_values(values: BTreeMap<String, serde_json::Value>) {
   let mut state = STATE.write().unwrap_or_else(PoisonError::into_inner);
   if state.values != values {
      state.values = values;
      state.block = pack(&state.params, &state.values);
   }
}

/// `params` laid out as the shader reads them, each from `values` when it
/// holds one that fits, else its default.
fn pack(params: &[Param], values: &BTreeMap<String, serde_json::Value>) -> Block {
   let mut floats = [0.0_f32; BLOCK_BYTES / 4];
   for (param, at) in params.iter().zip(offsets(params)) {
      let value = values.get(&param.name);
      let slot = at / 4;
      match &param.kind {
         Kind::Number { default, min, max } => {
            let number = value
               .and_then(serde_json::Value::as_f64)
               .filter(|number| number.is_finite())
               .unwrap_or(*default);
            // Past f32's range, `as` would give the shader infinity.
            let limit = f64::from(f32::MAX);
            let number = within(number, *min, *max).clamp(-limit, limit);
            #[expect(clippy::cast_possible_truncation, reason = "shaders read f32")]
            let number = number as f32;
            floats[slot] = number;
         },
         Kind::Color { default } => {
            let color = value
               .and_then(serde_json::Value::as_str)
               .and_then(parse_hex)
               .unwrap_or(*default);
            for (channel, byte) in color.into_iter().enumerate() {
               floats[slot + channel] = f32::from(byte) / 255.0;
            }
         },
         Kind::Switch { default } => {
            let on = value
               .and_then(serde_json::Value::as_bool)
               .unwrap_or(*default);
            floats[slot] = f32::from(u8::from(on));
         },
         Kind::Select { options } => {
            let index = value
               .and_then(serde_json::Value::as_str)
               .and_then(|picked| options.iter().position(|option| option == picked))
               .unwrap_or(0);
            // A `u32` in the block: its bits, not its value as a float.
            floats[slot] = f32::from_bits(u32::try_from(index).unwrap_or(0));
         },
      }
   }
   let mut block = [[0.0; 4]; 16];
   block.copy_from_slice(floats.as_chunks::<4>().0);
   block
}

#[cfg(test)]
mod tests {
   use super::*;

   fn params(tags: &[&str]) -> Vec<Param> {
      tags.iter().map(|tag| parse(tag).expect(tag)).collect()
   }

   #[test]
   fn reads_each_kind() {
      let [speed, glow, trails, mood] = params(&[
         "speed number 1 0.25..4 Speed of the blobs",
         "glow color #f80 Glow",
         "trails switch off",
         "mood select calm|wild Mood",
      ])
      .try_into()
      .expect("four");
      assert_eq!(speed.label, "Speed of the blobs");
      assert_eq!(speed.kind, Kind::Number {
         default: 1.0,
         min:     Some(0.25),
         max:     Some(4.0),
      });
      assert_eq!(glow.kind, Kind::Color {
         default: [255, 136, 0],
      });
      assert_eq!(trails.label, "trails");
      assert_eq!(trails.kind, Kind::Switch { default: false });
      assert_eq!(mood.kind, Kind::Select {
         options: vec!["calm".to_owned(), "wild".to_owned()],
      });
   }

   #[test]
   fn refuses_wgsl_keywords_as_names() {
      assert!(WGSL_RESERVED.is_sorted(), "binary_search needs it sorted");
      let mut naga = naga::keywords::wgsl::RESERVED.to_vec();
      naga.sort_unstable();
      assert_eq!(WGSL_RESERVED.as_slice(), naga, "naga's list");
      for name in [
         "active", "const", "default", "filter", "if", "loop", "NULL", "self", "Self", "switch",
         "target", "type",
      ] {
         assert!(
            parse(&format!("{name} number 1")).is_none(),
            "{name} should be refused"
         );
      }
      assert!(parse("filters number 1").is_some());
   }

   #[test]
   fn refuses_what_it_cant_read() {
      for tag in [
         "",
         "speed",
         "speed number",
         "speed number fast",
         "speed number inf",
         "2fast number 1",
         "__speed number 1",
         "speed slider 1",
         "glow color red",
         "glow color #12345",
         "glow color #+12345",
         "glow color #-1-1-1",
         "trails switch maybe",
         "mood select |",
      ] {
         assert_eq!(parse(tag), None, "{tag}");
      }
   }

   #[test]
   fn a_number_without_a_range_keeps_its_label() {
      let [speed] = params(&["speed number 2.5 How fast"])
         .try_into()
         .expect("one");
      assert_eq!(speed.label, "How fast");
      assert_eq!(speed.kind, Kind::Number {
         default: 2.5,
         min:     None,
         max:     None,
      });
   }

   #[test]
   fn lays_out_as_wgsl_does() {
      let all = params(&[
         "a number 1",
         "b color #ffffff",
         "c number 1",
         "d select x|y",
         "e color #000000",
      ]);
      // A vec3f starts on 16 bytes, and a scalar fills the 4 bytes after it.
      assert_eq!(offsets(&all), [0, 16, 28, 32, 48]);
   }

   #[test]
   fn keeps_what_fits_in_the_block() {
      let colors: Vec<Param> = (0..17)
         .map(|i| parse(&format!("c{i} color #ffffff")).expect("color"))
         .collect();
      assert_eq!(offsets(&colors).len(), 16);
   }

   #[test]
   fn packs_values_and_defaults() {
      let all = params(&[
         "speed number 1 0..2",
         "glow color #ff0000",
         "trails switch on",
         "mood select calm|wild",
      ]);
      let values: BTreeMap<String, serde_json::Value> =
         serde_json::from_str(r##"{"speed": 5, "glow": "#00ff00", "mood": "wild", "unknown": 1}"##)
            .expect("json");
      let block = pack(&all, &values);
      // Clamped to its range.
      assert_eq!(block[0][0], 2.0);
      assert_eq!(block[1][..3], [0.0, 1.0, 0.0]);
      // The switch kept its default, after the color's 12 bytes.
      assert_eq!(block[1][3], 1.0);
      assert_eq!(block[2][0].to_bits(), 1);
   }

   #[test]
   fn numbers_past_f32_stay_finite() {
      let all = params(&["far number 1e300", "near number 1"]);
      let values: BTreeMap<String, serde_json::Value> =
         serde_json::from_str(r#"{"near": -1e300}"#).expect("json");
      let block = pack(&all, &values);
      assert_eq!(block[0][..2], [f32::MAX, -f32::MAX]);
   }

   #[test]
   fn a_bad_value_falls_back_to_the_default() {
      let all = params(&["glow color #ff0000", "mood select calm|wild"]);
      let values: BTreeMap<String, serde_json::Value> =
         serde_json::from_str(r#"{"glow": "red", "mood": "loud"}"#).expect("json");
      let block = pack(&all, &values);
      assert_eq!(block[0][..3], [1.0, 0.0, 0.0]);
      assert_eq!(block[0][3].to_bits(), 0);
   }

   #[test]
   fn writes_the_struct() {
      let all = params(&["speed number 1", "glow color #ffffff", "mood select a|b"]);
      assert_eq!(
         wgsl(&types(&all)),
         "struct SunbirdParams {\n   speed: f32,\n   glow: vec3f,\n   mood: u32,\n}\n"
      );
      assert_eq!(wgsl(&[]), "");
   }

   #[test]
   fn round_trips_as_json() {
      let all = params(&["glow color #ff7a3c Glow", "speed number 1 0..4 Speed"]);
      let text = serde_json::to_string(&all).expect("json");
      assert_eq!(
         text,
         r##"[{"name":"glow","label":"Glow","kind":"color","default":"#ff7a3c"},{"name":"speed","label":"Speed","kind":"number","default":1.0,"min":0.0,"max":4.0}]"##
      );
      let back: Vec<Param> = serde_json::from_str(&text).expect("back");
      assert_eq!(back, all);
   }

   #[test]
   fn checks_what_a_theme_json_gives() {
      let given: Vec<Param> = serde_json::from_str(
         r#"[
            {"name": "speed", "kind": "number", "default": 9, "min": 4, "max": 1},
            {"name": "glow", "kind": "number", "default": 9, "min": 0, "max": 2},
            {"name": "audio: vec4f, x", "kind": "switch", "default": true},
            {"name": "mood", "kind": "select", "options": ["", ""]},
            {"name": "fog", "label": " ", "kind": "switch", "default": true}
         ]"#,
      )
      .expect("json");
      let mut kept = Vec::new();
      for param in given {
         push(&mut kept, param);
      }
      assert_eq!(kept, vec![
         Param {
            name:  "speed".to_owned(),
            label: "speed".to_owned(),
            kind:  Kind::Number {
               default: 9.0,
               min:     None,
               max:     None,
            },
         },
         Param {
            name:  "glow".to_owned(),
            label: "glow".to_owned(),
            kind:  Kind::Number {
               default: 2.0,
               min:     Some(0.0),
               max:     Some(2.0),
            },
         },
         Param {
            name:  "fog".to_owned(),
            label: "fog".to_owned(),
            kind:  Kind::Switch { default: true },
         },
      ]);
   }
}
