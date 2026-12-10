//! Turns a theme's WGSL background shader into what the GPU draws: naga
//! parses and validates it, then on Windows writes HLSL that
//! `d3dcompiler_47` (which Discord itself loads from System32) compiles to
//! D3D11 bytecode, on Linux writes SPIR-V for Vulkan, and on macOS writes
//! Metal Shading Language, which Metal compiles itself.

#[cfg(any(windows, target_os = "linux", test))]
use std::ffi::CString;
use std::{
   error::Error,
   fmt::{
      self,
      Write as _,
   },
};
#[cfg(windows)]
use std::{
   ffi::c_void,
   sync::OnceLock,
};

#[cfg(windows)] use naga::back::hlsl;
use naga::{
   Binding,
   Module,
   ResourceBinding,
   Scalar,
   ShaderStage,
   TypeInner,
   VectorSize,
   valid::{
      Capabilities,
      ModuleInfo,
      ValidationFlags,
      Validator,
   },
};

use crate::{
   css::{
      Placed,
      ShaderSource,
   },
   events::Signals,
   params::Ty,
   picture::Picture,
};

/// What every background shader can read as `sunbird`, appended after the
/// theme's code so errors keep the theme's line numbers. Pixels match
/// `@builtin(position)`: physical, from the window's top left.
const PRELUDE: &str = "
struct Sunbird {
   resolution: vec2f,
   mouse: vec2f,
   time: f32,
   scale: f32,
   focused: f32,
   mouse_down: f32,
   message: f32,
   mention: f32,
   dm: f32,
   sent: f32,
   typing: f32,
   typed: f32,
   began_typing: f32,
   voice_changed: f32,
   in_voice: f32,
   messages: f32,
   frame: f32,
   date: vec4f,
   audio: vec4f,
}
@group(0) @binding(0) var<uniform> sunbird: Sunbird;
@vertex
fn sunbird_fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
   let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
   return vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0);
}
";

/// What a shader with a `state` pass reads its buffer through, appended
/// when the theme's code names it. `state` reads what it drew the frame
/// before, the main pass what `state` drew this frame. `sunbird_buffer`
/// blends the four nearest pixels, so it can follow a flow; at pixel
/// centers such as `pos.xy` it is exact.
const BUFFER_PRELUDE: &str = "
@group(0) @binding(1) var sunbird_buffer_texture: texture_2d<f32>;
fn sunbird_texel(p: vec2i) -> vec4f {
   let last = vec2i(textureDimensions(sunbird_buffer_texture)) - vec2i(1);
   return textureLoad(sunbird_buffer_texture, clamp(p, vec2i(0), last), 0);
}
fn sunbird_buffer(p: vec2f) -> vec4f {
   let q = p - vec2f(0.5);
   let i = vec2i(floor(q));
   let f = q - floor(q);
   return mix(
      mix(sunbird_texel(i), sunbird_texel(i + vec2i(1, 0)), f.x),
      mix(sunbird_texel(i + vec2i(0, 1)), sunbird_texel(i + vec2i(1, 1)), f.x),
      f.y,
   );
}
";

/// What a shader reads the theme's `@image` tags through, appended when the
/// theme's code names them, with [`image_prelude`]'s functions for each
/// picture. `sunbird_rect_image` takes coordinates from a picture's top left
/// (0 to 1) and blends the four nearest pixels by hand, never past the
/// picture's edge: naga writes samplers for D3D12's sampler heap, which D3D11
/// lacks. `sunbird_rect_cover` gives the coordinates where a window pixel
/// falls when a picture of `size` covers the window, as CSS
/// `background-size: cover` does.
const IMAGE_PRELUDE: &str = "
@group(0) @binding(2) var sunbird_image_texture: texture_2d<f32>;
fn sunbird_image_texel(p: vec2i) -> vec4f {
   let last = vec2i(textureDimensions(sunbird_image_texture)) - vec2i(1);
   return textureLoad(sunbird_image_texture, clamp(p, vec2i(0), last), 0);
}
fn sunbird_rect_image(rect: vec4f, uv: vec2f) -> vec4f {
   let q = clamp(uv * rect.zw - vec2f(0.5), vec2f(0.0), rect.zw - vec2f(1.0));
   let i = vec2i(rect.xy + floor(q));
   let f = q - floor(q);
   return mix(
      mix(sunbird_image_texel(i), sunbird_image_texel(i + vec2i(1, 0)), f.x),
      mix(sunbird_image_texel(i + vec2i(0, 1)), sunbird_image_texel(i + vec2i(1, 1)), f.x),
      f.y,
   );
}
fn sunbird_rect_cover(size: vec2f, p: vec2f) -> vec2f {
   let scale = max(sunbird.resolution.x / size.x, sunbird.resolution.y / size.y);
   return (p - 0.5 * sunbird.resolution) / (size * scale) + vec2f(0.5);
}
";

/// [`IMAGE_PRELUDE`] and what reads each of `images`: `sunbird_image`,
/// `sunbird_image_size` and `sunbird_cover` for the unnamed `@image`, the
/// whole texture when nothing places it, and `sunbird_image_<name>`,
/// `sunbird_image_<name>_size` and `sunbird_cover_<name>` for each named one.
fn image_prelude(images: &[Placed]) -> String {
   let mut out = IMAGE_PRELUDE.to_owned();
   let vec4 = |[x, y, w, h]: [u32; 4]| format!("vec4f({x}.0, {y}.0, {w}.0, {h}.0)");
   let (rect, size) = match images.iter().find(|image| image.name.is_empty()) {
      Some(&Placed {
         rect: rect @ [_, _, w, h],
         ..
      }) => (vec4(rect), format!("vec2f({w}.0, {h}.0)")),
      None => {
         (
            "vec4f(vec2f(0.0), sunbird_image_size())".to_owned(),
            "vec2f(textureDimensions(sunbird_image_texture))".to_owned(),
         )
      },
   };
   let _ = write!(
      out,
      "fn sunbird_image_size() -> vec2f {{ return {size}; }}
fn sunbird_image(uv: vec2f) -> vec4f {{ return sunbird_rect_image({rect}, uv); }}
fn sunbird_cover(p: vec2f) -> vec2f {{ return sunbird_rect_cover(sunbird_image_size(), p); }}
"
   );
   for Placed { name, rect } in images.iter().filter(|image| !image.name.is_empty()) {
      let [_, _, w, h] = *rect;
      let rect = vec4(*rect);
      let _ = write!(
         out,
         "fn sunbird_image_{name}_size() -> vec2f {{ return vec2f({w}.0, {h}.0); }}
fn sunbird_image_{name}(uv: vec2f) -> vec4f {{ return sunbird_rect_image({rect}, uv); }}
fn sunbird_cover_{name}(p: vec2f) -> vec2f {{
   return sunbird_rect_cover(sunbird_image_{name}_size(), p);
}}
"
      );
   }
   out
}

const VERTEX_ENTRY: &str = "sunbird_fullscreen";
/// The optional pass drawing into the buffer, before the main one.
const STATE_ENTRY: &str = "state";
/// The main pass of a shader drawn at a `@resolution` below 100%: its own
/// main function draws into the buffer, as `state` would, and this stretches
/// the buffer over the window.
const STRETCH_ENTRY: &str = "sunbird_stretch";
/// What the theme's code names to read the buffer.
const BUFFER_NAMES: [&str; 2] = ["sunbird_buffer", "sunbird_texel"];
/// Big enough for any hand-written effect, small enough that a broken theme
/// can't stall the compiler thread for long.
const MAX_SOURCE_BYTES: usize = 64 * 1024;
/// Where `sunbird` is bound in the theme's WGSL.
const SUNBIRD_BINDING: ResourceBinding = ResourceBinding {
   group:   0,
   binding: 0,
};
/// The global [`PRELUDE`] declares.
const SUNBIRD_GLOBAL: &str = "sunbird";
/// Clamps every index the theme computes into what it indexes: SPIR-V and
/// Metal leave an access out of bounds undefined, and HLSL's writer already
/// restricts indexing.
#[cfg(any(
   target_os = "linux",
   all(target_arch = "aarch64", target_os = "macos"),
   test
))]
const CLAMPED: naga::proc::BoundsCheckPolicies = {
   use naga::proc::BoundsCheckPolicy::Restrict;
   naga::proc::BoundsCheckPolicies {
      index:         Restrict,
      buffer:        Restrict,
      image_load:    Restrict,
      binding_array: Restrict,
   }
};
/// Where the buffer is bound: `t1` in HLSL, set 0 binding 1 in SPIR-V.
const BUFFER_BINDING: ResourceBinding = ResourceBinding {
   group:   0,
   binding: 1,
};
/// The global [`BUFFER_PRELUDE`] declares.
const BUFFER_GLOBAL: &str = "sunbird_buffer_texture";
/// What the theme's code names to read its picture.
const IMAGE_NAMES: [&str; 2] = ["sunbird_image", "sunbird_cover"];
/// Where the picture is bound: `t2` in HLSL, set 0 binding 2 in SPIR-V.
const IMAGE_BINDING: ResourceBinding = ResourceBinding {
   group:   0,
   binding: 2,
};
/// The global [`IMAGE_PRELUDE`] declares.
const IMAGE_GLOBAL: &str = "sunbird_image_texture";

/// Whether `source` reads the theme's `@image`, so the picture is loaded
/// and bound for it.
#[must_use]
pub fn reads_image(source: &ShaderSource) -> bool {
   let code = uncommented(&source.code);
   IMAGE_NAMES.iter().any(|name| code.contains(name))
}

/// Whether `source` reads `sunbird.audio`, so Discord's sound is listened to
/// for it. Any `.audio` counts, so reading it from a copy of `sunbird` does.
#[cfg(any(windows, target_os = "linux", test))]
#[must_use]
pub fn reads_audio(source: &ShaderSource) -> bool {
   let code = uncommented(&source.code);
   code.match_indices('.').any(|(at, _)| {
      code[at + 1..]
         .trim_start()
         .strip_prefix("audio")
         .is_some_and(|rest| !rest.starts_with(|c: char| c == '_' || c.is_alphanumeric()))
   })
}

/// `code` without its comments, so a name only a comment mentions isn't
/// read. WGSL block comments nest.
fn uncommented(code: &str) -> String {
   let mut out = String::with_capacity(code.len());
   let mut depth = 0_usize;
   let mut rest = code;
   while let Some(c) = rest.chars().next() {
      if rest.starts_with("/*") {
         depth += 1;
         rest = &rest[2..];
      } else if depth > 0 && rest.starts_with("*/") {
         depth -= 1;
         rest = &rest[2..];
         if depth == 0 {
            out.push(' ');
         }
      } else if depth == 0 && rest.starts_with("//") {
         rest = &rest[line_end(rest)..];
      } else {
         if depth == 0 {
            out.push(c);
         }
         rest = &rest[c.len_utf8()..];
      }
   }
   out
}

/// The `sunbird` block, laid out as WGSL, HLSL and SPIR-V all pack it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Uniforms {
   pub resolution: [f32; 2],
   pub mouse:      [f32; 2],
   pub time:       f32,
   pub scale:      f32,
   pub focused:    f32,
   pub mouse_down: f32,
   pub discord:    Signals,
   /// Frames drawn into the buffer since it was made, 0 on the first, for a
   /// theme with a `state` pass.
   pub frame:      f32,
   /// Brings `date` to the 16 bytes a `vec4f` starts on.
   pub padding:    [f32; 1],
   /// The local date and time, as Shadertoy's `iDate`: year, month from 0,
   /// day of the month and seconds since midnight.
   pub date:       [f32; 4],
   /// How loud Discord's sound is, from 0 to 1: all of it, then its lows,
   /// mids and highs.
   pub audio:      [f32; 4],
   /// What the theme's `@param` tags hold, as `sunbird.param` reads them.
   pub param:      crate::params::Block,
}

impl Uniforms {
   /// What a shader drawing at `resolution` percent of the window these
   /// uniforms describe, into a buffer of `size`, reads: that size, and the
   /// mouse and the scale shrunk as the stretch reads the buffer.
   #[must_use]
   #[expect(
      clippy::cast_precision_loss,
      reason = "buffers are far below 2^24 pixels wide"
   )]
   pub fn shrunk(self, resolution: u8, size: (u32, u32)) -> Self {
      let share = f32::from(resolution.clamp(1, 100)) / 100.0;
      let [x, y] = self.mouse;
      Self {
         resolution: [size.0 as f32, size.1 as f32],
         mouse: [x * share, y * share],
         scale: self.scale * share,
         ..self
      }
   }
}

/// What the buffer measures for a window of `size` when the shader draws at
/// `resolution` percent of it.
#[must_use]
pub fn buffer_size(resolution: u8, size: (u32, u32)) -> (u32, u32) {
   let percent = u32::from(resolution.clamp(1, 100));
   let shrink = |side: u32| side.saturating_mul(percent).div_ceil(100).max(1);
   (shrink(size.0), shrink(size.1))
}

/// What the buffer is cleared to before each pass into it, so a pixel the
/// pass discards reads as zero rather than as two frames before. Below 100
/// percent the pass is the theme itself, which shows the opaque `fallback`
/// there, as at full size.
#[must_use]
pub const fn buffer_blank(resolution: u8, fallback: [f32; 4]) -> [f32; 4] {
   if resolution < 100 { fallback } else { [0.0; 4] }
}

/// Vertex and pixel shader bytecode for `ID3D11Device`.
#[cfg(windows)]
pub struct Bytecode {
   pub vertex:     Vec<u8>,
   pub pixel:      Vec<u8>,
   /// The `state` pass's pixel shader, which draws into the buffer.
   pub state:      Option<Vec<u8>>,
   /// The percent of the window's size the buffer measures.
   pub resolution: u8,
   /// The picture the shader reads, when it reads one.
   pub image:      Option<Picture>,
}

/// One SPIR-V module holding every stage, `sunbird` read from push
/// constants.
#[cfg(target_os = "linux")]
pub type Bytecode = Spirv;

/// Metal Shading Language holding every stage.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub type Bytecode = Msl;

/// The most operators a statement chains along one path of its expression.
/// naga, and FXC after it, recurse once for each, and naga only limits how
/// deep parentheses, braces and calls nest.
const MAX_OPERATORS: usize = 1024;
/// The most expressions the shader's constants may copy into it. naga copies
/// a constant's whole tree, shared parts again each time, wherever a function
/// uses it, so a few constants built from each other can ask for billions.
const MAX_CONST_COPIES: u64 = 1 << 18;

/// A word, number or punctuation byte of WGSL.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Token<'a> {
   Word(&'a str),
   Number,
   Punct(u8),
}

/// What WGSL counts as a line break, which ends a `//` comment.
const LINE_BREAKS: [char; 7] = [
   '\n', '\r', '\u{b}', '\u{c}', '\u{85}', '\u{2028}', '\u{2029}',
];

/// Where the `//` comment `rest` starts with ends.
fn line_end(rest: &str) -> usize {
   rest.find(LINE_BREAKS).unwrap_or(rest.len())
}

/// What WGSL counts as blank past ASCII.
const UNICODE_BLANKS: [char; 5] = ['\u{85}', '\u{200e}', '\u{200f}', '\u{2028}', '\u{2029}'];

/// Splits `code` into [`Token`]s, without its comments. Bytes past ASCII
/// count as word bytes, so names in other scripts stay whole, except WGSL's
/// blanks, which end a name like a space.
fn tokens(code: &str) -> Vec<Token<'_>> {
   let bytes = code.as_bytes();
   let word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_' || !byte.is_ascii();
   let blank = |at: usize| {
      code
         .get(at..)
         .and_then(|rest| rest.chars().next())
         .filter(|c| UNICODE_BLANKS.contains(c))
         .map_or(0, char::len_utf8)
   };
   let name = |at: usize| bytes.get(at).copied().is_some_and(word) && blank(at) == 0;
   let mut out = Vec::new();
   let mut pos = 0;
   while let Some(&byte) = bytes.get(pos) {
      let skip = blank(pos);
      if skip > 0 {
         pos += skip;
         continue;
      }
      let start = pos;
      pos += 1;
      if byte == b'/' && bytes.get(pos) == Some(&b'/') {
         pos += line_end(&code[pos..]);
      } else if byte == b'/' && bytes.get(pos) == Some(&b'*') {
         // Block comments nest.
         let mut depth = 0_usize;
         pos -= 1;
         while pos < bytes.len() {
            if bytes[pos..].starts_with(b"/*") {
               depth += 1;
               pos += 2;
            } else if bytes[pos..].starts_with(b"*/") {
               depth -= 1;
               pos += 2;
               if depth == 0 {
                  break;
               }
            } else {
               pos += 1;
            }
         }
      } else if byte.is_ascii_digit()
         || (byte == b'.' && bytes.get(pos).is_some_and(u8::is_ascii_digit))
      {
         while let Some(&next) = bytes.get(pos) {
            let sign =
               matches!(next, b'+' | b'-') && matches!(bytes[pos - 1], b'e' | b'E' | b'p' | b'P');
            if !(name(pos) || next == b'.' || sign) {
               break;
            }
            pos += 1;
         }
         out.push(Token::Number);
      } else if word(byte) {
         while name(pos) {
            pos += 1;
         }
         out.push(Token::Word(&code[start..pos]));
      } else if !byte.is_ascii_whitespace() {
         out.push(Token::Punct(byte));
      }
   }
   out
}

/// Refuses what would make naga or FXC recurse or allocate without bound, which
/// ends the whole process where `catch_unwind` can't help.
fn bounded(code: &str) -> Result<(), String> {
   let tokens = tokens(code);
   // The operators counted on the way to this point of the expression, and
   // for each open bracket, that count when it opened and the most any of its
   // arguments reached.
   let mut chained = 0_usize;
   let mut open: Vec<(usize, usize)> = Vec::new();
   for token in &tokens {
      let Token::Punct(byte) = *token else {
         continue;
      };
      match byte {
         b';' | b'{' | b'}' => {
            chained = 0;
            open.clear();
         },
         b'(' | b'[' => open.push((chained, chained)),
         b',' => {
            if let Some((at, most)) = open.last_mut() {
               *most = (*most).max(chained);
               chained = *at;
            }
         },
         b')' | b']' => {
            if let Some((_, most)) = open.pop() {
               chained = chained.max(most);
            }
         },
         _ => {},
      }
      if matches!(
         byte,
         b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'%'
            | b'&'
            | b'|'
            | b'^'
            | b'<'
            | b'>'
            | b'!'
            | b'~'
            | b'='
            | b'.'
            | b'['
      ) {
         chained += 1;
         if chained > MAX_OPERATORS {
            return Err(format!("a statement chains over {MAX_OPERATORS} operators"));
         }
      }
   }
   if const_copies(&tokens) > MAX_CONST_COPIES {
      return Err(format!(
         "its constants would copy into over {MAX_CONST_COPIES} expressions"
      ));
   }
   Ok(())
}

/// About how many expressions naga copies out of the `const`s in `tokens`:
/// each use of one costs its words and numbers, the `const`s it names
/// counted as their own cost.
fn const_copies(tokens: &[Token<'_>]) -> u64 {
   use std::collections::{
      HashMap,
      HashSet,
   };

   let cap = MAX_CONST_COPIES + 1;
   // Each initializer of each name, and where the names are declared.
   let mut inits: HashMap<&str, Vec<&[Token<'_>]>> = HashMap::new();
   let mut declared = HashSet::new();
   for (at, pair) in tokens.windows(2).enumerate() {
      let [Token::Word("const"), Token::Word(name)] = *pair else {
         continue;
      };
      let rest = &tokens[at + 2..];
      let end = rest
         .iter()
         .position(|token| *token == Token::Punct(b';'))
         .unwrap_or(rest.len());
      let init = rest[..end]
         .iter()
         .position(|token| *token == Token::Punct(b'='))
         .map_or(&[][..], |eq| &rest[eq + 1..end]);
      inits.entry(name).or_default().push(init);
      declared.insert(at + 1);
   }
   let mut cost: HashMap<&str, u64> = HashMap::new();
   let mut visiting = HashSet::new();
   for &name in inits.keys() {
      let mut stack = vec![(name, false)];
      while let Some((name, ready)) = stack.pop() {
         if cost.contains_key(name) {
            continue;
         }
         let names = inits[name]
            .iter()
            .flat_map(|init| init.iter())
            .filter_map(|token| {
               match *token {
                  Token::Word(word) if inits.contains_key(word) => Some(word),
                  _ => None,
               }
            });
         if ready {
            let one = |init: &&[Token<'_>]| {
               init.iter().fold(0_u64, |sum, token| {
                  let add = match *token {
                     Token::Word(word) => cost.get(word).copied().unwrap_or(1),
                     Token::Number => 1,
                     Token::Punct(_) => 0,
                  };
                  sum.saturating_add(add).min(cap)
               })
            };
            let most = inits[name].iter().map(one).max().unwrap_or(0);
            cost.insert(name, most);
            visiting.remove(name);
         } else if visiting.insert(name) {
            stack.push((name, true));
            // A cycle is naga's to refuse; it costs 1 here.
            stack.extend(
               names
                  .filter(|word| !visiting.contains(word))
                  .map(|word| (word, false)),
            );
         }
      }
   }
   tokens
      .iter()
      .enumerate()
      .filter(|(at, _)| !declared.contains(at))
      .fold(0_u64, |sum, (_, token)| {
         let add = match *token {
            Token::Word(word) => cost.get(word).copied().unwrap_or(0),
            _ => 0,
         };
         sum.saturating_add(add).min(cap)
      })
}

/// Why a theme's shader can't draw, at a line of the theme file when known.
#[derive(Debug, PartialEq, Eq)]
pub struct ShaderError {
   pub line:    Option<u32>,
   pub column:  Option<u32>,
   pub message: String,
}

impl ShaderError {
   fn plain(message: impl Into<String>) -> Self {
      Self {
         line:    None,
         column:  None,
         message: message.into(),
      }
   }
}

impl fmt::Display for ShaderError {
   fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
      match (self.line, self.column) {
         (Some(line), Some(column)) => write!(f, "line {line}, column {column}: {}", self.message),
         (Some(line), None) => write!(f, "line {line}: {}", self.message),
         _ => f.write_str(&self.message),
      }
   }
}

/// Builds what this OS draws `source` with, at `resolution` percent of the
/// window's size.
#[cfg(windows)]
pub fn build(source: &ShaderSource, resolution: u8) -> Result<Bytecode, String> {
   let hlsl = translate(source, resolution).map_err(|err| err.to_string())?;
   compile(&hlsl)
}

/// Builds what this OS draws `source` with, at `resolution` percent of the
/// window's size.
#[cfg(target_os = "linux")]
pub fn build(source: &ShaderSource, resolution: u8) -> Result<Bytecode, String> {
   spirv(source, resolution).map_err(|err| err.to_string())
}

/// Builds what this OS draws `source` with, at `resolution` percent of the
/// window's size.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub fn build(source: &ShaderSource, resolution: u8) -> Result<Bytecode, String> {
   msl(source, resolution).map_err(|err| err.to_string())
}

/// A theme's shader, parsed, validated and checked against what the draw
/// feeds it.
struct Checked {
   module:     Module,
   /// The main `@fragment` entry point's name.
   fragment:   String,
   /// The entry point drawing into the buffer first, if any.
   state:      Option<String>,
   /// The percent of the window's size the buffer measures.
   resolution: u8,
}

/// Parses and validates `source` with [`PRELUDE`] and checks its interface.
/// Below 100 percent, the theme's main function draws into the buffer at
/// that share of the window's size, and [`STRETCH_ENTRY`] is the main pass.
fn check(source: &ShaderSource, resolution: u8) -> Result<(Checked, ModuleInfo), ShaderError> {
   if source.code.len() > MAX_SOURCE_BYTES {
      return Err(ShaderError::plain(format!(
         "the shader is {} bytes, over the {MAX_SOURCE_BYTES} byte limit",
         source.code.len()
      )));
   }
   bounded(&source.code).map_err(ShaderError::plain)?;
   let buffer = tokens(&source.code)
      .iter()
      .any(|token| matches!(token, Token::Word(word) if BUFFER_NAMES.contains(word)));
   let resolution = resolution.clamp(1, 100);
   let stretch = resolution < 100;
   let mut full = format!("{}\n{}", source.code, prelude(&source.params));
   if buffer || stretch {
      full.push_str(BUFFER_PRELUDE);
   }
   if reads_image(source) {
      full.push_str(&image_prelude(&source.images));
   }
   if stretch {
      // Window pixels to buffer pixels; at 100 percent `pos.xy` itself.
      let _ = write!(
         full,
         "@fragment\nfn {STRETCH_ENTRY}(@builtin(position) pos: vec4f) -> @location(0) vec4f \
          {{\n   return sunbird_buffer(pos.xy * {resolution}.0 / 100.0);\n}}\n"
      );
   }
   let place = Placer::new(source);
   let module = naga::front::wgsl::parse_str(&full).map_err(|err| {
      let at = err.location(&full);
      // naga read on into the prelude, and the theme's code alone stops at
      // its own end: that code leaves a bracket open, not a name redefined.
      // Read without its trailing blanks, it ends after its last word.
      let code = source.code.trim_end();
      if at.is_some_and(|at| at.line_number > place.code_lines)
         && let Err(own) = naga::front::wgsl::parse_str(code)
         && let Some(end) = own.location(code)
         && usize::try_from(end.offset).is_ok_and(|end| end >= code.len())
      {
         return place.error(
            Some(end),
            format!("the code ends unfinished: {}", parse_message(&own)),
         );
      }
      place.error(at, parse_message(&err))
   })?;
   let info = Validator::new(ValidationFlags::all(), Capabilities::default())
      .validate(&module)
      .map_err(|err| {
         let mut message = err.as_inner().to_string();
         let mut cause = err.as_inner().source();
         while let Some(inner) = cause {
            message.push_str(": ");
            message.push_str(&inner.to_string());
            cause = inner.source();
         }
         if let Some((_, label)) = err.spans().next()
            && !label.is_empty()
         {
            let _ = write!(message, " ({label})");
         }
         place.error(err.location(&full), message)
      })?;
   let (fragment, state) = check_interface(&module)?;
   if buffer && !state {
      return Err(ShaderError::plain(format!(
         "sunbird_buffer reads what `{STATE_ENTRY}` draws: add a @fragment fn {STATE_ENTRY} \
          returning @location(0) vec4f"
      )));
   }
   let checked = match (stretch, state) {
      (false, state) => {
         Checked {
            module,
            fragment,
            state: state.then(|| STATE_ENTRY.to_owned()),
            resolution,
         }
      },
      (true, false) => {
         Checked {
            module,
            fragment: STRETCH_ENTRY.to_owned(),
            state: Some(fragment),
            resolution,
         }
      },
      (true, true) => {
         // The buffer is the theme's own: it picks what it draws small.
         warn!(
            "theme shader: @resolution only applies to shaders without a `{STATE_ENTRY}` pass, \
             drawing at full size"
         );
         return check(source, 100);
      },
   };
   Ok((checked, info))
}

/// [`PRELUDE`], with `sunbird.param` when the theme gives `@param` tags.
fn prelude(params: &[(String, Ty)]) -> String {
   if params.is_empty() {
      return PRELUDE.to_owned();
   }
   let declared = PRELUDE.replacen(
      "   audio: vec4f,\n}",
      "   audio: vec4f,\n   param: SunbirdParams,\n}",
      1,
   );
   format!("{declared}{}", crate::params::wgsl(params))
}

/// HLSL for one background shader, with the entry point names naga gave.
#[cfg(windows)]
pub struct Hlsl {
   pub vertex:       String,
   pub vertex_entry: String,
   pub pixel:        String,
   pub pixel_entry:  String,
   /// The `state` pass's pixel shader and entry point.
   pub state:        Option<(String, String)>,
   /// The percent of the window's size the buffer measures.
   pub resolution:   u8,
}

/// Parses, validates and translates `source` to HLSL for shader model 5.0.
#[cfg(windows)]
pub fn translate(source: &ShaderSource, resolution: u8) -> Result<Hlsl, ShaderError> {
   let (
      Checked {
         module,
         fragment,
         state,
         resolution,
      },
      info,
   ) = check(source, resolution)?;
   let options = hlsl::Options {
      shader_model: hlsl::ShaderModel::V5_0,
      ..hlsl::Options::default()
   };
   let write = |stage: ShaderStage, name: &str| -> Result<(String, String), ShaderError> {
      let pipeline = hlsl::PipelineOptions {
         entry_point: Some((stage, name.to_owned())),
      };
      // The vertex stage feeds the main pass, which matches what it feeds
      // `state`: both read builtins only.
      let pass = if stage == ShaderStage::Fragment {
         name
      } else {
         fragment.as_str()
      };
      let mut out = String::new();
      let reflection = hlsl::Writer::new(&mut out, &options, &pipeline)
         .write(
            &module,
            &info,
            hlsl::FragmentEntryPoint::new(&module, pass).as_ref(),
         )
         .map_err(|err| ShaderError::plain(format!("writing HLSL: {err}")))?;
      let entry = reflection
         .entry_point_names
         .into_iter()
         .next()
         .ok_or_else(|| ShaderError::plain("naga wrote no entry point"))?
         .map_err(|err| ShaderError::plain(format!("writing HLSL: {err}")))?;
      Ok((out, entry))
   };
   let (vertex, vertex_entry) = write(ShaderStage::Vertex, VERTEX_ENTRY)?;
   let (pixel, pixel_entry) = write(ShaderStage::Fragment, &fragment)?;
   let state = state
      .map(|state| write(ShaderStage::Fragment, &state))
      .transpose()?;
   Ok(Hlsl {
      vertex,
      vertex_entry,
      pixel,
      pixel_entry,
      state,
      resolution,
   })
}

/// A SPIR-V module with both entry points.
#[cfg(any(target_os = "linux", test))]
pub struct Spirv {
   pub words:          Vec<u32>,
   pub vertex_entry:   CString,
   pub fragment_entry: CString,
   /// The `state` pass's entry point, which draws into the buffer.
   pub state_entry:    Option<CString>,
   /// The percent of the window's size the buffer measures.
   pub resolution:     u8,
   /// The picture the shader reads, when it reads one.
   pub image:          Option<Picture>,
   /// Whether it reads `sunbird.param` from [`SPIRV_PARAM_SET`].
   pub params:         bool,
}

/// The bytes of `sunbird` a Vulkan draw pushes: all of it but `param`.
/// Vulkan only promises 128 bytes of push constants (RADV and llvmpipe give
/// 256), so the params, up to 256 bytes more, go in a uniform buffer at
/// [`SPIRV_PARAM_SET`] instead.
#[cfg(any(target_os = "linux", test))]
pub const PUSH_BYTES: usize = std::mem::offset_of!(Uniforms, param);
/// The descriptor set Vulkan reads `sunbird.param` from, at binding 0. Set 0
/// is made again for each buffer and picture, this one once per device.
#[cfg(any(target_os = "linux", test))]
pub const SPIRV_PARAM_SET: u32 = 1;

/// Parses, validates and translates `source` to SPIR-V 1.0. `sunbird` moves
/// to push constants, so a draw sets it with one command, and its `param`
/// block to [`SPIRV_PARAM_SET`]. Y isn't flipped: wgpu draws with a flipped
/// viewport, which the fullscreen triangle covers either way, and
/// `@builtin(position)` already counts from the top left.
#[cfg(any(target_os = "linux", test))]
pub fn spirv(source: &ShaderSource, resolution: u8) -> Result<Spirv, ShaderError> {
   use naga::back::spv;
   let (
      Checked {
         mut module,
         fragment,
         state,
         resolution,
      },
      _,
   ) = check(source, resolution)?;
   let params = split_for_vulkan(&mut module)?;
   // The private copy `split_for_vulkan` reads `sunbird` through counts as
   // non-uniform, though it holds the same values `check` already proved
   // uniform.
   let flags = if params {
      ValidationFlags::all() - ValidationFlags::CONTROL_FLOW_UNIFORMITY
   } else {
      ValidationFlags::all()
   };
   let info = Validator::new(flags, Capabilities::IMMEDIATES)
      .validate(&module)
      .map_err(|err| ShaderError::plain(format!("moving `sunbird` to push constants: {err}")))?;
   let options = spv::Options {
      lang_version: (1, 0),
      flags: spv::WriterFlags::empty(),
      bounds_check_policies: CLAMPED,
      ..spv::Options::default()
   };
   let words = spv::write_vec(&module, &info, &options, None)
      .map_err(|err| ShaderError::plain(format!("writing SPIR-V: {err}")))?;
   let name = |name: &str| {
      CString::new(name).map_err(|_| ShaderError::plain("an entry point name holds a NUL"))
   };
   Ok(Spirv {
      words,
      vertex_entry: name(VERTEX_ENTRY)?,
      fragment_entry: name(&fragment)?,
      state_entry: state.as_deref().map(name).transpose()?,
      resolution,
      image: None,
      params,
   })
}

/// Moves `sunbird` to push constants for SPIR-V. With `@param` tags, only
/// its first [`PUSH_BYTES`] go there and `param` to a uniform buffer at
/// [`SPIRV_PARAM_SET`] binding 0; `sunbird` becomes a private copy that each
/// fragment entry point fills from both before the theme's code runs, so the
/// theme reads it whole as before. Returns whether the module reads params.
#[cfg(any(target_os = "linux", test))]
fn split_for_vulkan(module: &mut Module) -> Result<bool, ShaderError> {
   use naga::{
      AddressSpace,
      Block,
      Expression,
      GlobalVariable,
      MemoryDecorations,
      Span,
      Statement,
      Type,
   };
   let (sunbird, var) = module
      .global_variables
      .iter_mut()
      .find(|(_, var)| var.binding == Some(SUNBIRD_BINDING))
      .ok_or_else(|| ShaderError::plain("the prelude's `sunbird` is missing"))?;
   var.binding = None;
   let whole = var.ty;
   let TypeInner::Struct { members, .. } = &module.types[whole].inner else {
      return Err(ShaderError::plain("the prelude's `sunbird` isn't a struct"));
   };
   let Some(param) = members
      .iter()
      .position(|member| member.name.as_deref() == Some("param"))
   else {
      var.space = AddressSpace::Immediate;
      return Ok(false);
   };
   var.space = AddressSpace::Private;
   let offset = members[param].offset;
   let block_ty = members[param].ty;
   if usize::try_from(offset) != Ok(PUSH_BYTES) || param + 1 != members.len() {
      return Err(ShaderError::plain(
         "`sunbird.param` isn't where the uniforms put it",
      ));
   }
   let pushed = members[..param].to_vec();
   let fields = u32::try_from(param).map_err(|_| ShaderError::plain("`sunbird` is too big"))?;
   let push_ty = module.types.insert(
      Type {
         name:  Some("SunbirdPush".to_owned()),
         inner: TypeInner::Struct {
            members: pushed,
            span:    offset,
         },
      },
      Span::UNDEFINED,
   );
   let [push, block] = [
      ("sunbird_push", AddressSpace::Immediate, None, push_ty),
      (
         "sunbird_param",
         AddressSpace::Uniform,
         Some(ResourceBinding {
            group:   SPIRV_PARAM_SET,
            binding: 0,
         }),
         block_ty,
      ),
   ]
   .map(|(name, space, binding, ty)| {
      module.global_variables.append(
         GlobalVariable {
            name: Some(name.to_owned()),
            space,
            binding,
            ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
         },
         Span::UNDEFINED,
      )
   });
   for entry in module
      .entry_points
      .iter_mut()
      .filter(|entry| entry.stage == ShaderStage::Fragment)
   {
      let exprs = &mut entry.function.expressions;
      let copy = exprs.append(Expression::GlobalVariable(sunbird), Span::UNDEFINED);
      let push = exprs.append(Expression::GlobalVariable(push), Span::UNDEFINED);
      let block = exprs.append(Expression::GlobalVariable(block), Span::UNDEFINED);
      // Globals are in scope from the start; what reads them is emitted.
      let start = exprs.len();
      let mut components = Vec::with_capacity(param + 1);
      for index in 0..fields {
         let field = exprs.append(
            Expression::AccessIndex { base: push, index },
            Span::UNDEFINED,
         );
         components.push(exprs.append(Expression::Load { pointer: field }, Span::UNDEFINED));
      }
      components.push(exprs.append(Expression::Load { pointer: block }, Span::UNDEFINED));
      let value = exprs.append(
         Expression::Compose {
            ty: whole,
            components,
         },
         Span::UNDEFINED,
      );
      let fill = Block::from_vec(vec![
         Statement::Emit(exprs.range_from(start)),
         Statement::Store {
            pointer: copy,
            value,
         },
      ]);
      let body = std::mem::replace(&mut entry.function.body, fill);
      entry.function.body.extend_block(body);
   }
   Ok(true)
}

/// Metal Shading Language with every entry point, and the names naga gave
/// them.
#[cfg(any(all(target_arch = "aarch64", target_os = "macos"), test))]
pub struct Msl {
   pub source:         String,
   pub vertex_entry:   String,
   pub fragment_entry: String,
   /// The `state` pass's entry point, which draws into the buffer.
   pub state_entry:    Option<String>,
   /// The percent of the window's size the buffer measures.
   pub resolution:     u8,
   /// The picture the shader reads, when it reads one.
   pub image:          Option<Picture>,
}

/// The argument table slot Metal reads `sunbird` from: a draw sets it with
/// `setFragmentBytes`, so no buffer is made for it.
#[cfg(any(all(target_arch = "aarch64", target_os = "macos"), test))]
pub const MSL_SUNBIRD: u8 = 0;
/// The texture slot of the buffer.
#[cfg(any(all(target_arch = "aarch64", target_os = "macos"), test))]
pub const MSL_BUFFER: u8 = 0;
/// The texture slot of the picture.
#[cfg(any(all(target_arch = "aarch64", target_os = "macos"), test))]
pub const MSL_IMAGE: u8 = 1;

/// Parses, validates and translates `source` to Metal Shading Language 2.0.
/// Metal's `[[position]]` counts from the top left like
/// `@builtin(position)`, and its clip space points Y up like Direct3D's, so
/// the fullscreen triangle needs nothing more.
#[cfg(any(all(target_arch = "aarch64", target_os = "macos"), test))]
pub fn msl(source: &ShaderSource, resolution: u8) -> Result<Msl, ShaderError> {
   use naga::back::msl;
   let (
      Checked {
         module,
         fragment,
         state,
         resolution,
      },
      info,
   ) = check(source, resolution)?;
   let resources = msl::EntryPointResources {
      resources: [
         (SUNBIRD_BINDING, msl::BindTarget {
            buffer: Some(MSL_SUNBIRD),
            ..msl::BindTarget::default()
         }),
         (BUFFER_BINDING, msl::BindTarget {
            texture: Some(MSL_BUFFER),
            ..msl::BindTarget::default()
         }),
         (IMAGE_BINDING, msl::BindTarget {
            texture: Some(MSL_IMAGE),
            ..msl::BindTarget::default()
         }),
      ]
      .into_iter()
      .collect(),
      ..msl::EntryPointResources::default()
   };
   let options = msl::Options {
      lang_version: (2, 0),
      per_entry_point_map: module
         .entry_points
         .iter()
         .map(|entry| (entry.name.clone(), resources.clone()))
         .collect(),
      fake_missing_bindings: false,
      bounds_check_policies: CLAMPED,
      ..msl::Options::default()
   };
   let (code, translated) =
      msl::write_string(&module, &info, &options, &msl::PipelineOptions::default())
         .map_err(|err| ShaderError::plain(format!("writing Metal: {err}")))?;
   // naga renames entry points Metal reserves, such as `main`.
   let mut names = Vec::new();
   for (entry, name) in module.entry_points.iter().zip(translated.entry_point_names) {
      let name = name
         .map_err(|err| ShaderError::plain(format!("writing Metal for {}: {err}", entry.name)))?;
      names.push((entry.name.as_str(), name));
   }
   let name = |entry: &str| {
      names
         .iter()
         .find(|(wgsl, _)| *wgsl == entry)
         .map(|(_, metal)| metal.clone())
         .ok_or_else(|| ShaderError::plain(format!("naga wrote no {entry} for Metal")))
   };
   Ok(Msl {
      vertex_entry: name(VERTEX_ENTRY)?,
      fragment_entry: name(&fragment)?,
      state_entry: state.as_deref().map(name).transpose()?,
      source: code,
      resolution,
      image: None,
   })
}

/// Checks that the theme gives one `@fragment` entry point, and maybe a
/// `state` one, each reading only builtins and returning one color, and
/// binds nothing but `sunbird` and the buffer. Returns the main entry
/// point's name and whether `state` is there.
fn check_interface(module: &Module) -> Result<(String, bool), ShaderError> {
   let (states, mains): (Vec<_>, Vec<_>) = module
      .entry_points
      .iter()
      .filter(|ep| ep.stage == ShaderStage::Fragment && ep.name != STRETCH_ENTRY)
      .partition(|ep| ep.name == STATE_ENTRY);
   let entry = match mains.as_slice() {
      [] => {
         return Err(ShaderError::plain(
            "no @fragment function: the background shader needs one returning @location(0) vec4f",
         ));
      },
      [entry] => *entry,
      _ => {
         return Err(ShaderError::plain(format!(
            "more than one @fragment function: keep one, plus `{STATE_ENTRY}` for a buffer"
         )));
      },
   };
   let builtin_only = |binding: Option<&Binding>, ty| {
      match binding {
         Some(Binding::BuiltIn(_)) => true,
         Some(Binding::Location { .. }) => false,
         None => {
            matches!(&module.types[ty].inner, TypeInner::Struct { members, .. }
               if members.iter().all(|m| matches!(m.binding, Some(Binding::BuiltIn(_)))))
         },
      }
   };
   for pass in mains.iter().chain(&states) {
      if !pass
         .function
         .arguments
         .iter()
         .all(|arg| builtin_only(arg.binding.as_ref(), arg.ty))
      {
         return Err(ShaderError::plain(format!(
            "{} can only take builtins such as @builtin(position): there is no vertex data",
            pass.name
         )));
      }
      let returns_color = pass.function.result.as_ref().is_some_and(|result| {
         matches!(result.binding, Some(Binding::Location { location: 0, .. }))
            && module.types[result.ty].inner
               == TypeInner::Vector {
                  size:   VectorSize::Quad,
                  scalar: Scalar::F32,
               }
      });
      if !returns_color {
         return Err(ShaderError::plain(format!(
            "{} must return @location(0) vec4f",
            pass.name
         )));
      }
   }
   let ours = [
      (SUNBIRD_BINDING, SUNBIRD_GLOBAL),
      (BUFFER_BINDING, BUFFER_GLOBAL),
      (IMAGE_BINDING, IMAGE_GLOBAL),
   ];
   if let Some(other) = module.global_variables.iter().find(|(_, var)| {
      var.binding.is_some_and(|binding| {
         !ours
            .iter()
            .any(|&(at, name)| binding == at && var.name.as_deref() == Some(name))
      })
   }) {
      return Err(ShaderError::plain(format!(
         "{} is bound to a resource, but background shaders only get `sunbird`, `sunbird_buffer` \
          and `sunbird_image`",
         other.1.name.as_deref().unwrap_or("a global")
      )));
   }
   Ok((entry.name.clone(), !states.is_empty()))
}

/// naga's message for `err`, with its first label when that says more.
fn parse_message(err: &naga::front::wgsl::ParseError) -> String {
   let label = err
      .labels()
      .next()
      .map(|(_, label)| label)
      .filter(|label| !label.is_empty() && *label != err.message());
   label.map_or_else(
      || err.message().to_owned(),
      |label| format!("{} ({label})", err.message()),
   )
}

/// Maps a location in the theme's code plus [`PRELUDE`] back to the theme
/// file.
struct Placer {
   first_line: u32,
   code_lines: u32,
}

impl Placer {
   fn new(source: &ShaderSource) -> Self {
      let code_lines = source.code.matches('\n').count() + 1;
      Self {
         first_line: source.line.max(1),
         code_lines: u32::try_from(code_lines).unwrap_or(u32::MAX),
      }
   }

   fn error(&self, at: Option<naga::SourceLocation>, message: String) -> ShaderError {
      match at {
         Some(at) if at.line_number <= self.code_lines => {
            ShaderError {
               line: Some(self.first_line.saturating_add(at.line_number - 1)),
               column: Some(at.line_position),
               message,
            }
         },
         Some(_) => {
            ShaderError::plain(format!(
               "{message} (in Sunbird's own `sunbird` uniforms or `{VERTEX_ENTRY}`, which the \
                theme must not redefine)"
            ))
         },
         None => ShaderError::plain(message),
      }
   }
}

/// Compiles both stages of `hlsl` with `D3DCompile`.
#[cfg(windows)]
pub fn compile(hlsl: &Hlsl) -> Result<Bytecode, String> {
   Ok(Bytecode {
      vertex:     d3d_compile(&hlsl.vertex, &hlsl.vertex_entry, "vs_5_0")?,
      pixel:      d3d_compile(&hlsl.pixel, &hlsl.pixel_entry, "ps_5_0")?,
      state:      hlsl
         .state
         .as_ref()
         .map(|(pixel, entry)| d3d_compile(pixel, entry, "ps_5_0"))
         .transpose()?,
      resolution: hlsl.resolution,
      image:      None,
   })
}

#[cfg(windows)]
type D3dCompileFn = unsafe extern "system" fn(
   src: *const c_void,
   len: usize,
   name: *const u8,
   defines: *const c_void,
   include: *const c_void,
   entry: *const u8,
   target: *const u8,
   flags1: u32,
   flags2: u32,
   code: *mut *mut c_void,
   errors: *mut *mut c_void,
) -> i32;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
   fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
   fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
   fn FreeLibrary(module: *mut c_void) -> i32;
}

#[cfg(windows)]
fn d3d_compile_fn() -> Option<D3dCompileFn> {
   // Kept once found only, so a build after a failed lookup looks again.
   static FUNC: OnceLock<usize> = OnceLock::new();
   let addr = if let Some(&addr) = FUNC.get() {
      addr
   } else {
      let found = find_d3d_compile()?;
      *FUNC.get_or_init(|| found)
   };
   // SAFETY: `addr` is `D3DCompile`, whose signature is `D3dCompileFn`.
   Some(unsafe { std::mem::transmute::<usize, D3dCompileFn>(addr) })
}

/// Loads `d3dcompiler_47` from System32 and finds `D3DCompile` in it, letting
/// the DLL go again when it lacks it.
#[cfg(windows)]
fn find_d3d_compile() -> Option<usize> {
   const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
   let name = "d3dcompiler_47.dll"
      .encode_utf16()
      .chain([0])
      .collect::<Vec<u16>>();
   // SAFETY: `name` is NUL-terminated UTF-16, and the loader only searches
   // System32.
   let module = unsafe {
      LoadLibraryExW(
         name.as_ptr(),
         std::ptr::null_mut(),
         LOAD_LIBRARY_SEARCH_SYSTEM32,
      )
   };
   if module.is_null() {
      return None;
   }
   // SAFETY: `module` is loaded and the name is NUL-terminated.
   let addr = unsafe { GetProcAddress(module, c"D3DCompile".as_ptr().cast()) }.addr();
   if addr == 0 {
      // SAFETY: `module` is the reference loaded above, released once.
      unsafe { FreeLibrary(module) };
      return None;
   }
   Some(addr)
}

/// `ID3DBlob`: `GetBufferPointer` and `GetBufferSize` after `IUnknown`.
#[cfg(windows)]
fn take_blob(blob: *mut c_void) -> Vec<u8> {
   if blob.is_null() {
      return Vec::new();
   }
   // SAFETY: `blob` is a live `ID3DBlob` that `D3DCompile` handed over with
   // one reference, released here after its bytes are copied.
   unsafe {
      let vtbl = *blob.cast::<*const usize>();
      let pointer: unsafe extern "system" fn(*mut c_void) -> *const u8 =
         std::mem::transmute(*vtbl.add(3));
      let size: unsafe extern "system" fn(*mut c_void) -> usize = std::mem::transmute(*vtbl.add(4));
      let release: unsafe extern "system" fn(*mut c_void) -> u32 =
         std::mem::transmute(*vtbl.add(2));
      let (data, len) = (pointer(blob), size(blob));
      let bytes = if data.is_null() || len == 0 {
         Vec::new()
      } else {
         std::slice::from_raw_parts(data, len).to_vec()
      };
      release(blob);
      bytes
   }
}

#[cfg(windows)]
fn d3d_compile(source: &str, entry: &str, target: &str) -> Result<Vec<u8>, String> {
   const OPTIMIZATION_LEVEL3: u32 = 1 << 15;
   let compile = d3d_compile_fn().ok_or("d3dcompiler_47.dll has no D3DCompile")?;
   let entry = CString::new(entry).map_err(|_| "entry point name holds a NUL")?;
   let target = CString::new(target).map_err(|_| "target holds a NUL")?;
   let mut code = std::ptr::null_mut();
   let mut errors = std::ptr::null_mut();
   // SAFETY: the source pointer and length describe `source`, the names are
   // NUL-terminated, and both out pointers are valid for writes.
   let hr = unsafe {
      compile(
         source.as_ptr().cast(),
         source.len(),
         c"sunbird-background".as_ptr().cast(),
         std::ptr::null(),
         std::ptr::null(),
         entry.as_ptr().cast(),
         target.as_ptr().cast(),
         OPTIMIZATION_LEVEL3,
         0,
         &raw mut code,
         &raw mut errors,
      )
   };
   let log = String::from_utf8_lossy(&take_blob(errors))
      .trim()
      .to_owned();
   let code = take_blob(code);
   if hr < 0 || code.is_empty() {
      let first = log
         .lines()
         .find(|line| line.contains("error"))
         .unwrap_or(&log);
      return Err(format!("D3DCompile {hr:#x}: {first}"));
   }
   Ok(code)
}

#[cfg(test)]
mod tests {
   use super::*;

   fn source(code: &str) -> ShaderSource {
      ShaderSource {
         code:   code.to_owned(),
         line:   10,
         params: Vec::new(),
         images: Vec::new(),
      }
   }

   const GLOW: &str = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let d = distance(pos.xy, sunbird.mouse) / sunbird.scale;
   let glow = exp(-d * 0.01) * (0.6 + 0.4 * sin(sunbird.time));
   return vec4f(vec3f(0.1, 0.05, 0.2) + glow, 1.0);
}
";

   /// The instructions of a SPIR-V module, after its 5-word header.
   fn instructions(words: &[u32]) -> Vec<&[u32]> {
      let mut out = Vec::new();
      let mut rest = &words[5..];
      while let Some(&first) = rest.first() {
         let count = (first >> 16) as usize;
         assert!(count > 0 && count <= rest.len(), "malformed SPIR-V");
         out.push(&rest[..count]);
         rest = &rest[count..];
      }
      out
   }

   /// A NUL-terminated SPIR-V literal string.
   fn literal(words: &[u32]) -> String {
      let bytes = words
         .iter()
         .flat_map(|word| word.to_le_bytes())
         .collect::<Vec<u8>>();
      let end = bytes
         .iter()
         .position(|&byte| byte == 0)
         .unwrap_or(bytes.len());
      String::from_utf8_lossy(&bytes[..end]).into_owned()
   }

   #[test]
   fn writes_spirv_reading_sunbird_from_push_constants() {
      const OP_ENTRY_POINT: u32 = 15;
      const OP_VARIABLE: u32 = 59;
      const OP_DECORATE: u32 = 71;
      const PUSH_CONSTANT: u32 = 9;
      const BINDING: u32 = 33;
      const DESCRIPTOR_SET: u32 = 34;
      let spirv = spirv(&source(GLOW), 100).expect("valid shader");
      assert_eq!(spirv.words[0], 0x0723_0203, "SPIR-V magic");
      assert_eq!(spirv.vertex_entry.to_str(), Ok(VERTEX_ENTRY));
      assert_eq!(spirv.fragment_entry.to_str(), Ok("main"));
      let ops = instructions(&spirv.words);
      let opcode = |op: &&[u32]| op[0] & 0xFFFF;
      let mut entries = ops
         .iter()
         .filter(|op| opcode(op) == OP_ENTRY_POINT)
         .map(|op| literal(&op[3..]))
         .collect::<Vec<_>>();
      entries.sort();
      assert_eq!(entries, ["main", VERTEX_ENTRY]);
      assert!(
         ops.iter()
            .any(|op| opcode(op) == OP_VARIABLE && op[3] == PUSH_CONSTANT),
         "sunbird is a push constant block"
      );
      assert!(
         !ops
            .iter()
            .any(|op| opcode(op) == OP_DECORATE && matches!(op[2], BINDING | DESCRIPTOR_SET)),
         "nothing is bound"
      );
   }

   #[test]
   fn writes_metal_reading_sunbird_from_buffer_0() {
      let metal = msl(&source(GLOW), 100).expect("valid shader");
      assert_eq!(metal.vertex_entry, VERTEX_ENTRY);
      assert_eq!(metal.fragment_entry, "main_", "Metal reserves main");
      assert!(metal.state_entry.is_none());
      let reads = format!("constant Sunbird& sunbird [[buffer({MSL_SUNBIRD})]]");
      assert!(metal.source.contains(&reads), "{}", metal.source);
      // naga pads the block to WGSL's layout, which `Uniforms` follows.
      assert!(
         metal.source.contains("float frame;\n    char _pad17[4];"),
         "{}",
         metal.source
      );
      assert_eq!(size_of::<Uniforms>(), 368);
   }

   #[cfg(windows)]
   #[test]
   fn compiles_a_mouse_glow_to_d3d_bytecode() {
      let hlsl = translate(&source(GLOW), 100).expect("valid shader");
      assert!(hlsl.pixel.contains("register(b0)"), "{}", hlsl.pixel);
      let bytecode = compile(&hlsl).expect("D3DCompile");
      // Every DXBC container starts with its magic.
      assert_eq!(&bytecode.vertex[..4], b"DXBC");
      assert_eq!(&bytecode.pixel[..4], b"DXBC");
   }

   #[test]
   fn points_errors_at_the_theme_file() {
      let code = "\n@fragment\nfn main() -> @location(0) vec4f {\n   return vec4f(nope);\n}\n";
      let err = check(&source(code), 100).err().expect("unknown identifier");
      assert_eq!(err.line, Some(13), "{err}");
      assert!(err.message.contains("nope"), "{err}");
   }

   #[test]
   fn code_left_open_is_the_themes_error() {
      let main = "@fragment fn main() -> @location(0) vec4f { return vec4f(1.0); }";
      let cases = [
         ("fn broken(", 11),
         ("fn broken(x: f32", 17),
         ("const a = array(1.0,", 21),
         // A theme file has the block's closing brace on a line of its own.
         ("fn broken(x: f32\n   ", 17),
      ];
      for (open, column) in cases {
         let code = format!("{main}\n{open}");
         let err = check(&source(&code), 100).err().expect(open);
         assert_eq!(
            (err.line, err.column),
            (Some(11), Some(column)),
            "{open}: {err}"
         );
         assert!(
            err.message.starts_with("the code ends unfinished"),
            "{open}: {err}"
         );
      }
   }

   #[test]
   fn refuses_what_would_overflow_or_exhaust_the_compiler() {
      let main = |body: &str| {
         source(&format!(
            "@fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {{ let x = \
             pos.x; {body} }}"
         ))
      };
      let passes = |source: &ShaderSource, what: &str| {
         check(source, 100).expect(what);
      };
      let refused = |source: &ShaderSource, expected: &str| {
         let err = check(source, 100).err().expect("refused");
         assert!(err.to_string().contains(expected), "{err}");
      };
      refused(
         &main(&format!("return vec4f(x{});", "+x".repeat(2000))),
         "operators",
      );
      refused(
         &main(&format!("return pos{};", ".xyzw".repeat(2000))),
         "operators",
      );
      refused(
         &main(&format!("let b = {}true; return pos;", "!".repeat(2000))),
         "operators",
      );
      // Calls between the operators don't start the count again.
      refused(
         &main(&format!("return vec4f(x{});", "+max(x, 0.0)".repeat(1100))),
         "operators",
      );
      let nested = |k: usize| {
         let list = |item: &str| vec![item; k].join(", ");
         format!(
            "const a = array({});\nconst b = array({});\nconst c = array({});\nconst d = \
             array({});\n",
            list("0.0"),
            list("a"),
            list("b"),
            list("c")
         )
      };
      refused(
         &source(&format!(
            "{}@fragment fn main() -> @location(0) vec4f {{ return vec4f(d[0][0][0][0]); }}",
            nested(100)
         )),
         "constants",
      );

      // Long shaders that stay shallow pass, and comments count for nothing.
      passes(
         &main(&format!("/* {} */ return pos;", "-x".repeat(3000))),
         "a long comment",
      );
      let lines = "y = y * 0.5 + 0.25;\n".repeat(1500);
      passes(
         &main(&format!("var y = x; {lines} return vec4f(y);")),
         "many statements",
      );
      let table = format!(
         "const table = array({});\n@fragment fn main(@builtin(position) pos: vec4f) -> \
          @location(0) vec4f {{ return vec4f(table[u32(pos.x) % 256u]{}); }}",
         vec!["-0.5"; 256].join(", "),
         " + table[1]".repeat(40)
      );
      passes(&source(&table), "a table");
      passes(
         &source(&format!(
            "{}@fragment fn main() -> @location(0) vec4f {{ return vec4f(b[0][0]); }}",
            nested(8)
         )),
         "small nested constants",
      );
   }

   #[test]
   fn refuses_what_the_draw_cannot_feed() {
      let cases = [
         ("fn helper() {}", "no @fragment"),
         (
            "@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f { return vec4f(uv, \
             0.0, 1.0); }",
            "builtins",
         ),
         (
            "@fragment fn main() -> @location(0) vec2f { return vec2f(0.0); }",
            "vec4f",
         ),
         (
            "@group(0) @binding(1) var<uniform> extra: f32;\n@fragment fn main() -> @location(0) \
             vec4f { return vec4f(extra); }",
            "only get `sunbird`",
         ),
         (
            "struct Sunbird { x: f32 }\n@fragment fn main() -> @location(0) vec4f { return \
             vec4f(1.0); }",
            "must not redefine",
         ),
         (
            "@group(0) @binding(0) var<uniform> other: vec4f;\n@fragment fn main() -> \
             @location(0) vec4f { return other; }",
            "only get `sunbird`",
         ),
      ];
      for (code, expected) in cases {
         let err = check(&source(code), 100).err().expect(code);
         assert!(err.to_string().contains(expected), "{code}: {err}");
      }
   }

   #[test]
   fn names_in_comments_read_nothing() {
      let commented = source(
         "// sunbird_image(uv) and sunbird.audio\n/* sunbird_buffer /* nested */ sunbird_cover \
          */\n@fragment fn main() -> @location(0) vec4f { return vec4f(1.0); }",
      );
      assert!(!reads_image(&commented));
      assert!(!reads_audio(&commented));
      let (checked, _) = check(&commented, 100).expect("needs no state pass");
      assert!(checked.state.is_none());
   }

   #[test]
   fn hears_audio_read_through_a_copy() {
      let main = |body: &str| {
         source(&format!(
            "@fragment fn main() -> @location(0) vec4f {{ {body} }}"
         ))
      };
      assert!(reads_audio(&main("return sunbird.audio;")));
      assert!(reads_audio(&main("let s = sunbird; return s . audio;")));
      assert!(!reads_audio(&main("let audio = 1.0; return vec4f(audio);")));
      assert!(!reads_audio(&main("return vec4f(sunbird.audio_ish);")));
   }

   /// A shader indexing an array with what it computes.
   const DYNAMIC_INDEX: &str = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   var colors = array<vec4f, 3>(vec4f(1.0), vec4f(0.5), vec4f(0.0));
   return colors[u32(pos.x)];
}
";

   #[test]
   fn clamps_computed_indices_on_spirv_and_metal() {
      const OP_EXT_INST: u32 = 12;
      const UMIN: u32 = 38;
      let metal = msl(&source(DYNAMIC_INDEX), 100).expect("valid shader");
      assert!(
         metal.source.contains("metal::min(unsigned("),
         "{}",
         metal.source
      );
      let spirv = spirv(&source(DYNAMIC_INDEX), 100).expect("valid shader");
      assert!(
         instructions(&spirv.words)
            .iter()
            .any(|op| op[0] & 0xFFFF == OP_EXT_INST && op[4] == UMIN),
         "the index goes through UMin"
      );
   }

   #[test]
   fn uniforms_match_the_prelude_layout() {
      let module = naga::front::wgsl::parse_str(PRELUDE).expect("prelude parses");
      let (members, span) = module
         .types
         .iter()
         .find_map(|(_, ty)| {
            match &ty.inner {
               TypeInner::Struct { members, span } if ty.name.as_deref() == Some("Sunbird") => {
                  Some((members, *span))
               },
               _ => None,
            }
         })
         .expect("prelude declares Sunbird");
      let offset = |name: &str| {
         members
            .iter()
            .find(|m| m.name.as_deref() == Some(name))
            .map(|m| m.offset as usize)
      };
      let discord = std::mem::offset_of!(Uniforms, discord);
      let expected = [
         ("resolution", std::mem::offset_of!(Uniforms, resolution)),
         ("mouse", std::mem::offset_of!(Uniforms, mouse)),
         ("time", std::mem::offset_of!(Uniforms, time)),
         ("mouse_down", std::mem::offset_of!(Uniforms, mouse_down)),
         ("message", discord + std::mem::offset_of!(Signals, message)),
         (
            "began_typing",
            discord + std::mem::offset_of!(Signals, began_typing),
         ),
         (
            "in_voice",
            discord + std::mem::offset_of!(Signals, in_voice),
         ),
         (
            "messages",
            discord + std::mem::offset_of!(Signals, messages),
         ),
      ];
      for (name, at) in expected {
         assert_eq!(offset(name), Some(at), "{name}");
      }
      assert_eq!(offset("frame"), Some(std::mem::offset_of!(Uniforms, frame)));
      assert_eq!(offset("date"), Some(std::mem::offset_of!(Uniforms, date)));
      assert_eq!(offset("audio"), Some(std::mem::offset_of!(Uniforms, audio)));
      // Two vec2f and every other member one f32 before the padding, then
      // `date` and `audio`.
      let used = std::mem::offset_of!(Uniforms, padding);
      assert_eq!(members.len(), used / size_of::<f32>() - 2 + 2);
      assert_eq!(
         (span as usize).next_multiple_of(16),
         std::mem::offset_of!(Uniforms, param)
      );
      assert_eq!(
         size_of::<Uniforms>() % 16,
         0,
         "constant buffers come in 16 bytes"
      );
   }

   #[test]
   fn a_shader_reads_its_params_where_the_uniforms_put_them() {
      let given: Vec<_> = ["speed number 1", "glow color #ffffff", "mood select a|b"]
         .iter()
         .map(|tag| crate::params::parse(tag).expect("param"))
         .collect();
      let types = crate::params::types(&given);
      let module = naga::front::wgsl::parse_str(&prelude(&types)).expect("prelude parses");
      let param = module.types.iter().find_map(|(_, ty)| {
         match &ty.inner {
            TypeInner::Struct { members, .. } if ty.name.as_deref() == Some("Sunbird") => {
               members
                  .iter()
                  .find(|member| member.name.as_deref() == Some("param"))
                  .map(|member| member.offset as usize)
            },
            _ => None,
         }
      });
      assert_eq!(param, Some(std::mem::offset_of!(Uniforms, param)));
      let mut shader = source(
         "@fragment\nfn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n   let wild \
          = f32(sunbird.param.mood);\n   return vec4f(sunbird.param.glow * sunbird.param.speed, \
          wild);\n}\n",
      );
      shader.params = types;
      check(&shader, 100).expect("reads its params");
      spirv(&shader, 100).expect("SPIR-V");
      msl(&shader, 100).expect("Metal");
      #[cfg(windows)]
      compile(&translate(&shader, 100).expect("HLSL")).expect("D3DCompile");
      shader.params = Vec::new();
      assert!(check(&shader, 100).is_err(), "no @param, no sunbird.param");
   }

   /// A theme's params, in a shader reading them as `sunbird.param` from a
   /// helper, from a copy of `sunbird` and in a branch on them that takes a
   /// derivative.
   fn reading_params() -> ShaderSource {
      let given: Vec<_> = (0..16)
         .map(|i| crate::params::parse(&format!("c{i} color #ffffff")).expect("param"))
         .chain(crate::params::parse("speed number 1"))
         .collect();
      let mut shader = source(
         "fn glow() -> vec3f { return sunbird.param.c15; }
@fragment
fn main(@builtin(position)           pos: vec4f) -> @location(0) vec4f {
   let all = sunbird;
   var color = glow() *           all.param.c0 * sunbird.time;
   if all.param.c1.x > 0.5 {
      color *=           fwidth(pos.x);
   }
   return vec4f(color, 1.0);
}
",
      );
      shader.params = crate::params::types(&given);
      shader
   }

   #[test]
   fn vulkan_pushes_at_most_128_bytes() {
      // Every Vulkan device takes 128 bytes of push constants, and RADV and
      // llvmpipe no more than 256.
      const { assert!(PUSH_BYTES <= 128) };
      let shader = reading_params();
      // The number sits in the last color's fourth float.
      assert_eq!(
         shader.params.len(),
         17,
         "16 colors and a number fill the block"
      );
      let (Checked { mut module, .. }, _) = check(&shader, 100).expect("reads its params");
      assert!(
         split_for_vulkan(&mut module).expect("splits"),
         "reads params"
      );
      let span = |space| {
         let mut found = module
            .global_variables
            .iter()
            .filter(|(_, var)| var.space == space);
         let (_, var) = found.next().expect("one global");
         assert!(found.next().is_none(), "only one global in {space:?}");
         (
            var.binding,
            module.types[var.ty].inner.size(module.to_ctx()),
         )
      };
      assert_eq!(
         span(naga::AddressSpace::Immediate),
         (None, u32::try_from(PUSH_BYTES).expect("small"))
      );
      let block = u32::try_from(size_of::<crate::params::Block>()).expect("small");
      assert_eq!(
         span(naga::AddressSpace::Uniform),
         (
            Some(ResourceBinding {
               group:   SPIRV_PARAM_SET,
               binding: 0,
            }),
            block
         )
      );
      let spirv = spirv(&shader, 100).expect("SPIR-V");
      assert!(spirv.params);
      msl(&shader, 100).expect("Metal");
      #[cfg(windows)]
      compile(&translate(&shader, 100).expect("HLSL")).expect("D3DCompile");
   }

   #[test]
   fn vulkan_pushes_all_of_sunbird_without_params() {
      let (Checked { mut module, .. }, _) = check(&source(GLOW), 100).expect("valid shader");
      assert!(!split_for_vulkan(&mut module).expect("moves sunbird"));
      let pushed = module
         .global_variables
         .iter()
         .find(|(_, var)| var.space == naga::AddressSpace::Immediate)
         .map(|(_, var)| module.types[var.ty].inner.size(module.to_ctx()) as usize);
      assert_eq!(pushed, Some(PUSH_BYTES));
      assert!(!spirv(&source(GLOW), 100).expect("SPIR-V").params);
   }

   #[test]
   fn a_shader_can_read_discord_events() {
      let code = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let ping = exp(-sunbird.mention * 2.0) + exp(-sunbird.message * 4.0) * 0.3;
   let call = sunbird.in_voice * (0.5 + 0.5 * sin(sunbird.time));
   let fresh = fract(sunbird.messages * 0.618) + step(sunbird.sent, 1.0) + sunbird.dm;
   let chat = sunbird.typing + sunbird.typed + sunbird.began_typing + sunbird.voice_changed;
   return vec4f(ping, call, fresh + chat, 1.0);
}
";
      #[cfg(windows)]
      compile(&translate(&source(code), 100).expect("translates")).expect("compiles");
      spirv(&source(code), 100).expect("writes SPIR-V");
   }

   #[test]
   fn a_shader_can_read_the_date() {
      let code = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let day = sunbird.date.w / 86400.0;
   return vec4f(day, sunbird.date.y / 11.0, sunbird.date.z / 31.0, 1.0);
}
";
      spirv(&source(code), 100).expect("writes SPIR-V");
   }

   #[test]
   fn a_shader_can_read_the_audio() {
      let code = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let beat = sunbird.audio.x * (0.5 + 0.5 * sunbird.audio.y);
   return vec4f(beat, sunbird.audio.z, sunbird.audio.w, 1.0);
}
";
      #[cfg(windows)]
      compile(&translate(&source(code), 100).expect("translates")).expect("compiles");
      spirv(&source(code), 100).expect("writes SPIR-V");
   }

   #[test]
   fn a_shader_can_read_a_picture() {
      const DECORATE: u32 = 71;
      const BINDING: u32 = 33;
      let code = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let uv = sunbird_cover(pos.xy) + vec2f(0.01 * sin(sunbird.time), 0.0);
   return vec4f(sunbird_image(uv).rgb * (0.8 + 0.2 * sunbird.audio.x), 1.0);
}
";
      assert!(reads_image(&source(code)));
      assert!(!reads_image(&source(GLOW)));
      let written = spirv(&source(code), 100).expect("writes SPIR-V");
      // The picture is loaded with the theme, not with the shader.
      assert!(written.image.is_none());
      let ops = instructions(&written.words);
      assert!(
         ops.iter()
            .any(|op| op[0] & 0xFFFF == DECORATE && op[2] == BINDING && op[3] == 2),
         "the picture sits at binding 2"
      );
      #[cfg(windows)]
      {
         let hlsl = translate(&source(code), 100).expect("translates");
         assert!(hlsl.pixel.contains("register(t2)"), "{}", hlsl.pixel);
         assert!(!hlsl.pixel.contains("Sampler"), "no sampler to bind");
         compile(&hlsl).expect("compiles");
      }
      let metal = msl(&source(code), 100).expect("writes Metal");
      assert!(metal.image.is_none());
      let reads = format!("[[texture({MSL_IMAGE})]]");
      assert!(metal.source.contains(&reads), "{}", metal.source);
      // At a lower resolution the picture is read in the pass drawing small.
      spirv(&source(code), 50).expect("writes SPIR-V at 50%");
      msl(&source(code), 50).expect("writes Metal at 50%");
   }

   #[test]
   fn a_shader_can_read_named_pictures() {
      let code = "
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let moon = sunbird_image_moon(sunbird_cover_moon(pos.xy)) * sunbird_image_moon_size().x;
   return sunbird_image(sunbird_cover(pos.xy)) + moon;
}
";
      let mut shader = source(code);
      assert!(reads_image(&shader));
      assert!(check(&shader, 100).is_err(), "no picture named moon");
      // Before the pictures are loaded, as after.
      for rect in [[0; 4], [16, 0, 8, 8]] {
         shader.images = vec![
            Placed {
               name: String::new(),
               rect: [0, 0, 16, 9],
            },
            Placed {
               name: "moon".to_owned(),
               rect,
            },
         ];
         spirv(&shader, 100).expect("writes SPIR-V");
         msl(&shader, 100).expect("writes Metal");
         #[cfg(windows)]
         compile(&translate(&shader, 100).expect("translates")).expect("compiles");
      }
   }

   /// Trails: `state` fades what it drew and adds a dot under the mouse,
   /// the main pass shows it.
   const TRAILS: &str = "
@fragment
fn state(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   let dot = step(distance(pos.xy, sunbird.mouse), 4.0);
   let old = select(sunbird_buffer(pos.xy), vec4f(0.0), sunbird.frame < 0.5);
   return max(old * 0.9, vec4f(dot));
}
@fragment
fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
   return vec4f(sunbird_texel(vec2i(pos.xy)).rgb, 1.0);
}
";

   #[test]
   fn a_state_pass_reads_the_buffer() {
      const DECORATE: u32 = 71;
      const BINDING: u32 = 33;
      let spirv = spirv(&source(TRAILS), 100).expect("writes SPIR-V");
      assert_eq!(spirv.fragment_entry.to_str(), Ok("main"));
      assert_eq!(
         spirv.state_entry.as_deref().map(std::ffi::CStr::to_str),
         Some(Ok(STATE_ENTRY))
      );
      let ops = instructions(&spirv.words);
      assert!(
         ops.iter()
            .any(|op| op[0] & 0xFFFF == DECORATE && op[2] == BINDING && op[3] == 1),
         "the buffer sits at binding 1"
      );
      let metal = msl(&source(TRAILS), 100).expect("writes Metal");
      assert_eq!(metal.state_entry.as_deref(), Some(STATE_ENTRY));
      let reads = format!("[[texture({MSL_BUFFER})]]");
      assert_eq!(metal.source.matches(&reads).count(), 2, "{}", metal.source);
      #[cfg(windows)]
      {
         let hlsl = translate(&source(TRAILS), 100).expect("translates");
         let (state, _) = hlsl.state.as_ref().expect("a state pass");
         assert!(state.contains("register(t1)"), "{state}");
         let bytecode = compile(&hlsl).expect("compiles");
         assert_eq!(
            bytecode.state.as_deref().map(|code| &code[..4]),
            Some(&b"DXBC"[..])
         );
      }
   }

   #[test]
   fn the_buffer_needs_a_state_pass() {
      let code = "@fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f { return \
                  sunbird_buffer(pos.xy); }";
      let err = check(&source(code), 100).err().expect("no state pass");
      assert!(err.to_string().contains("fn state"), "{err}");
      let plain = check(&source(GLOW), 100).expect("valid shader").0;
      assert!(plain.state.is_none(), "no state pass without one");
      let lookalike = "@fragment fn main() -> @location(0) vec4f { let sunbird_buffer_strength = \
                       0.5; return vec4f(sunbird_buffer_strength); }";
      check(&source(lookalike), 100).expect("reads no buffer");
   }

   #[test]
   fn comments_and_names_end_at_every_wgsl_line_break() {
      for brk in ["\r", "\u{b}", "\u{c}", "\u{85}", "\u{2028}", "\u{2029}"] {
         let code = format!(
            "@fragment fn main(@builtin(position) pos: vec4f) -> @location(0) vec4f {{ return // \
             note{brk}sunbird_buffer{brk}(pos.xy); }}"
         );
         let err = check(&source(&code), 100).err().expect("reads the buffer");
         assert!(err.to_string().contains("fn state"), "{brk:?}: {err}");
      }
   }

   #[test]
   fn a_lower_resolution_draws_main_into_the_buffer() {
      let (checked, _) = check(&source(GLOW), 50).expect("valid shader");
      assert_eq!(checked.fragment, STRETCH_ENTRY);
      assert_eq!(checked.state.as_deref(), Some("main"));
      assert_eq!(checked.resolution, 50);
      let spirv = spirv(&source(GLOW), 50).expect("writes SPIR-V");
      assert_eq!(spirv.fragment_entry.to_str(), Ok(STRETCH_ENTRY));
      assert_eq!(spirv.resolution, 50);
      assert_eq!(
         spirv.state_entry.as_deref().map(std::ffi::CStr::to_str),
         Some(Ok("main"))
      );
      let metal = msl(&source(GLOW), 50).expect("writes Metal");
      assert_eq!(
         (metal.fragment_entry.as_str(), metal.state_entry.as_deref()),
         (STRETCH_ENTRY, Some("main_"))
      );
      assert_eq!(metal.resolution, 50);
      #[cfg(windows)]
      {
         let hlsl = translate(&source(GLOW), 50).expect("translates");
         let bytecode = compile(&hlsl).expect("compiles");
         assert!(bytecode.state.is_some(), "main draws into the buffer");
         assert_eq!(bytecode.resolution, 50);
      }
      // A theme with its own buffer keeps it, at full size.
      let (trails, _) = check(&source(TRAILS), 50).expect("valid shader");
      assert_eq!(trails.fragment, "main");
      assert_eq!(trails.state.as_deref(), Some(STATE_ENTRY));
      assert_eq!(trails.resolution, 100);
      let (full, _) = check(&source(GLOW), 100).expect("valid shader");
      assert_eq!((full.fragment.as_str(), full.state), ("main", None));
   }

   #[test]
   fn a_lower_resolution_shrinks_what_the_shader_sees() {
      let window = Uniforms {
         resolution: [1001.0, 600.0],
         mouse: [500.0, 300.0],
         scale: 1.5,
         ..Uniforms::default()
      };
      assert_eq!(buffer_size(50, (1001, 600)), (501, 300));
      // The size of the buffer it draws, rounded up from 500.5.
      let half = window.shrunk(50, (501, 300));
      assert_eq!(half.resolution, [501.0, 300.0]);
      assert_eq!(half.mouse, [250.0, 150.0]);
      assert!((half.scale - 0.75).abs() < f32::EPSILON);
      let whole = window.shrunk(100, (1001, 600));
      assert_eq!(whole.resolution, window.resolution);
      assert_eq!(buffer_size(25, (3, 1)), (1, 1));
      assert_eq!(buffer_size(100, (1920, 1080)), (1920, 1080));
   }
}
