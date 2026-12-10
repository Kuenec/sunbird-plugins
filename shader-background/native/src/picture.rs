//! The pictures a theme's `@image` tags name, which its background shader
//! reads with `sunbird_image`. Each comes from a file in the themes folder or
//! a `data:` URL, is decoded from PNG or JPEG to RGBA, and shrinks to fit
//! what every GPU can read. Several are packed into one, so the shader still
//! reads a single texture.

use std::{
   fs,
   io::Cursor,
   path::{
      Component,
      Path,
   },
};

use base64::{
   Engine as _,
   alphabet,
   engine::{
      DecodePaddingMode,
      GeneralPurpose,
      GeneralPurposeConfig,
   },
};
use zune_core::{
   colorspace::ColorSpace,
   options::DecoderOptions,
};

/// A decoded picture: rows of RGBA bytes from the top left.
#[derive(Clone, PartialEq, Eq)]
pub struct Picture {
   pub width:  u32,
   pub height: u32,
   pub rgba:   Vec<u8>,
}

impl std::fmt::Debug for Picture {
   fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
      write!(f, "Picture({}x{})", self.width, self.height)
   }
}

/// The longest side a picture keeps, which every Vulkan device can sample.
const MAX_SIDE: u32 = 4096;
/// The largest picture file read.
const MAX_BYTES: u64 = 32 * 1024 * 1024;
/// The most pixels decoded, a bit more than an 8K photo.
const MAX_PIXELS: u64 = 40_000_000;

impl Picture {
   /// What a shader reads when its picture can't be loaded: one opaque
   /// black pixel, so a broken theme never shows the desktop.
   pub fn missing() -> Self {
      Self {
         width:  1,
         height: 1,
         rgba:   vec![0, 0, 0, 255],
      }
   }
}

/// Loads what `image` names: a `data:` URL, or a file in `dir` that doesn't
/// lead out of it, shrunk to at most `pixels` pixels as soon as it is
/// decoded.
pub fn load(image: &str, dir: &Path, pixels: u64) -> Result<Picture, String> {
   let bytes = match image.strip_prefix("data:") {
      Some(url) => from_data_url(url)?,
      None => read_contained(dir, image)?,
   };
   decode(&bytes).map(|picture| shrink(picture, pixels))
}

/// The pixels each of `count` pictures packed together keeps: one
/// [`MAX_SIDE`] square shared out evenly. Kept at [`MAX_SIDE`] each, 9
/// pictures would hold 576 MB until [`pack`].
#[must_use]
pub fn share(count: usize) -> u64 {
   let count = u64::try_from(count.max(1)).unwrap_or(u64::MAX);
   (u64::from(MAX_SIDE) * u64::from(MAX_SIDE) / count).max(1)
}

fn from_data_url(url: &str) -> Result<Vec<u8>, String> {
   let (kind, data) = url.split_once(',').ok_or("a data: URL needs a comma")?;
   if !kind.ends_with(";base64") {
      return Err("only base64 data: URLs hold pictures".to_owned());
   }
   if data.len() as u64 > MAX_BYTES / 3 * 4 + 4 {
      return Err("the data: URL is over 32 MB".to_owned());
   }
   let lenient = GeneralPurpose::new(
      &alphabet::STANDARD,
      GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
   );
   lenient
      .decode(data.trim())
      .map_err(|err| format!("decoding the data: URL: {err}"))
}

fn read_contained(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
   let missing = || format!("no {name} in the themes folder");
   // Anything but plain names could lead out before the check below, and
   // Windows signs in to a network share just to look at a path on it.
   let plain = !name.contains(':')
      && Path::new(name)
         .components()
         .all(|part| matches!(part, Component::Normal(_)));
   if !plain {
      return Err(missing());
   }
   let canonical_dir =
      fs::canonicalize(dir).map_err(|err| format!("reading the themes folder: {err}"))?;
   let file = fs::canonicalize(dir.join(name)).map_err(|_| missing())?;
   if !file.starts_with(&canonical_dir) || !file.is_file() {
      return Err(missing());
   }
   let len = fs::metadata(&file)
      .map_err(|err| format!("reading {name}: {err}"))?
      .len();
   if len > MAX_BYTES {
      return Err(format!("{name} is over 32 MB"));
   }
   fs::read(&file).map_err(|err| format!("reading {name}: {err}"))
}

fn decode(bytes: &[u8]) -> Result<Picture, String> {
   if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
      decode_png(bytes)
   } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
      decode_jpeg(bytes)
   } else {
      Err("it isn't a PNG or JPEG picture".to_owned())
   }
}

fn check_size(width: u32, height: u32) -> Result<(), String> {
   if width == 0 || height == 0 || u64::from(width) * u64::from(height) > MAX_PIXELS {
      return Err(format!("a {width}x{height} picture is too big"));
   }
   Ok(())
}

fn decode_png(bytes: &[u8]) -> Result<Picture, String> {
   let limits = png::Limits {
      bytes: 256 * 1024 * 1024,
   };
   let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
   decoder.set_transformations(png::Transformations::normalize_to_color8());
   let mut reader = decoder
      .read_info()
      .map_err(|err| format!("reading the PNG: {err}"))?;
   let (width, height) = (reader.info().width, reader.info().height);
   check_size(width, height)?;
   let size = reader.output_buffer_size().ok_or("the PNG is too big")?;
   let mut pixels = vec![0; size];
   let out = reader
      .next_frame(&mut pixels)
      .map_err(|err| format!("decoding the PNG: {err}"))?;
   if out.bit_depth != png::BitDepth::Eight {
      return Err("the PNG didn't decode to 8-bit samples".to_owned());
   }
   let channels = match out.color_type {
      png::ColorType::Grayscale => 1,
      png::ColorType::GrayscaleAlpha => 2,
      png::ColorType::Rgb => 3,
      png::ColorType::Rgba => 4,
      png::ColorType::Indexed => return Err("the PNG's palette wasn't expanded".to_owned()),
   };
   pixels.truncate(out.buffer_size());
   to_rgba(&pixels, channels, out.width, out.height)
}

fn decode_jpeg(bytes: &[u8]) -> Result<Picture, String> {
   let options = DecoderOptions::default()
      .jpeg_set_out_colorspace(ColorSpace::RGBA)
      .set_max_width(16_384)
      .set_max_height(16_384);
   let mut decoder = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(bytes), options);
   decoder
      .decode_headers()
      .map_err(|err| format!("reading the JPEG: {err}"))?;
   let info = decoder.info().ok_or("the JPEG has no header")?;
   let (width, height) = (u32::from(info.width), u32::from(info.height));
   check_size(width, height)?;
   let pixels = decoder
      .decode()
      .map_err(|err| format!("decoding the JPEG: {err}"))?;
   let channels = decoder
      .output_colorspace()
      .map_or(4, |space| space.num_components());
   to_rgba(&pixels, channels, width, height)
}

/// Spreads `channels` samples a pixel (gray, gray and alpha, RGB or RGBA) to
/// RGBA.
fn to_rgba(pixels: &[u8], channels: usize, width: u32, height: u32) -> Result<Picture, String> {
   let count = width as usize * height as usize;
   let pixels = pixels
      .get(..count * channels)
      .ok_or("the picture decoded short")?;
   let rgba = match channels {
      4 => pixels.to_vec(),
      3 => {
         let (rgb, _) = pixels.as_chunks::<3>();
         rgb.iter()
            .flat_map(|&[r, g, b]| [r, g, b, u8::MAX])
            .collect()
      },
      2 => {
         let (gray, _) = pixels.as_chunks::<2>();
         gray.iter().flat_map(|&[g, a]| [g, g, g, a]).collect()
      },
      1 => pixels.iter().flat_map(|&g| [g, g, g, u8::MAX]).collect(),
      _ => return Err(format!("{channels} samples a pixel")),
   };
   Ok(Picture {
      width,
      height,
      rgba,
   })
}

/// Puts `pictures` side by side in one, on shelves, and gives where each one
/// sits: left, top, width and height. When they don't fit in [`MAX_SIDE`]
/// square, they all shrink by the same whole factor until they do. A single
/// picture comes back as it is.
pub fn pack(mut pictures: Vec<Picture>) -> (Picture, Vec<[u32; 4]>) {
   if pictures.len() <= 1 {
      let picture = pictures.pop().unwrap_or_else(Picture::missing);
      let rect = [0, 0, picture.width, picture.height];
      return (picture, vec![rect]);
   }
   let mut factor = 1;
   let (width, height, rects) = loop {
      let sizes: Vec<(u32, u32)> = pictures
         .iter()
         .map(|picture| shrunk_size(picture, factor))
         .collect();
      if let Some(placed) = place(&sizes) {
         break placed;
      }
      factor += 1;
   };
   let mut rgba = vec![0; width as usize * height as usize * 4];
   for (picture, &[left, top, w, h]) in pictures.into_iter().zip(&rects) {
      let picture = if factor > 1 {
         shrink_by(&picture, factor)
      } else {
         picture
      };
      let row = w as usize * 4;
      for y in 0..h as usize {
         let at = ((top as usize + y) * width as usize + left as usize) * 4;
         rgba[at..at + row].copy_from_slice(&picture.rgba[y * row..(y + 1) * row]);
      }
   }
   (
      Picture {
         width,
         height,
         rgba,
      },
      rects,
   )
}

/// Where pictures of `sizes` go on shelves, the tallest first: the width and
/// height they take and each one's rectangle, or `None` when they don't fit
/// in [`MAX_SIDE`] square. Shelves start about as wide as a square of their
/// area, then as wide as allowed.
fn place(sizes: &[(u32, u32)]) -> Option<(u32, u32, Vec<[u32; 4]>)> {
   let widest = sizes.iter().map(|&(width, _)| width).max().unwrap_or(1);
   let area: u64 = sizes
      .iter()
      .map(|&(width, height)| u64::from(width) * u64::from(height))
      .sum();
   let square = u32::try_from(area.isqrt()).unwrap_or(MAX_SIDE);
   [square.max(widest), MAX_SIDE]
      .into_iter()
      .filter(|&width| widest <= width && width <= MAX_SIDE)
      .find_map(|width| shelves(sizes, width))
}

fn shelves(sizes: &[(u32, u32)], width: u32) -> Option<(u32, u32, Vec<[u32; 4]>)> {
   let mut order: Vec<usize> = (0..sizes.len()).collect();
   order.sort_by_key(|&i| std::cmp::Reverse(sizes[i].1));
   let mut rects = vec![[0; 4]; sizes.len()];
   let (mut x, mut top, mut shelf, mut used) = (0, 0, 0, 0);
   for i in order {
      let (w, h) = sizes[i];
      if x + w > width {
         top += shelf;
         x = 0;
         shelf = 0;
      }
      rects[i] = [x, top, w, h];
      x += w;
      shelf = shelf.max(h);
      used = used.max(x);
   }
   let height = top + shelf;
   (height <= MAX_SIDE).then_some((used, height, rects))
}

/// The size [`shrink_by`] gives `picture`.
fn shrunk_size(picture: &Picture, factor: u32) -> (u32, u32) {
   (
      (picture.width / factor).max(1),
      (picture.height / factor).max(1),
   )
}

/// Shrinks `picture` by the smallest whole factor that fits its longest side
/// in [`MAX_SIDE`] and it in `pixels`.
fn shrink(picture: Picture, pixels: u64) -> Picture {
   let longest = picture.width.max(picture.height);
   let mut factor = longest.div_ceil(MAX_SIDE).max(1);
   // At `longest` it is one pixel, so this ends.
   loop {
      let (width, height) = shrunk_size(&picture, factor);
      if u64::from(width) * u64::from(height) <= pixels || factor >= longest {
         break;
      }
      factor += 1;
   }
   if factor == 1 {
      return picture;
   }
   shrink_by(&picture, factor)
}

/// Shrinks `picture` `factor` times, each pixel the mean of the block it
/// stands for.
fn shrink_by(picture: &Picture, factor: u32) -> Picture {
   let factor = factor.max(1) as usize;
   let (from_width, from_height) = (picture.width as usize, picture.height as usize);
   let (width, height) = ((from_width / factor).max(1), (from_height / factor).max(1));
   let mut rgba = Vec::with_capacity(width * height * 4);
   for y in 0..height {
      for x in 0..width {
         let mut sum = [0_u32; 4];
         let mut count = 0;
         for sy in (y * factor..(y + 1) * factor).take_while(|&sy| sy < from_height) {
            for sx in (x * factor..(x + 1) * factor).take_while(|&sx| sx < from_width) {
               let at = (sy * from_width + sx) * 4;
               for (total, &sample) in sum.iter_mut().zip(&picture.rgba[at..at + 4]) {
                  *total += u32::from(sample);
               }
               count += 1;
            }
         }
         rgba.extend(sum.map(|total| u8::try_from(total / count.max(1)).unwrap_or(u8::MAX)));
      }
   }
   Picture {
      width: u32::try_from(width).unwrap_or(1),
      height: u32::try_from(height).unwrap_or(1),
      rgba,
   }
}

#[cfg(test)]
mod tests {
   use super::*;

   /// A PNG of `width` by `height` RGB pixels, red growing to the right.
   fn png(width: u32, height: u32) -> Vec<u8> {
      let mut out = Vec::new();
      let mut encoder = png::Encoder::new(&mut out, width, height);
      encoder.set_color(png::ColorType::Rgb);
      encoder.set_depth(png::BitDepth::Eight);
      let mut writer = encoder.write_header().expect("header");
      let row = (0..width).flat_map(|x| [u8::try_from(x % 256).unwrap_or(0), 10, 20]);
      let data = (0..height).flat_map(|_| row.clone()).collect::<Vec<u8>>();
      writer.write_image_data(&data).expect("pixels");
      writer.finish().expect("finish");
      out
   }

   #[test]
   fn a_png_reads_as_rgba() {
      let picture = decode(&png(3, 2)).expect("decodes");
      assert_eq!((picture.width, picture.height), (3, 2));
      assert_eq!(&picture.rgba[..8], &[0, 10, 20, 255, 1, 10, 20, 255]);
   }

   #[test]
   fn a_data_url_holds_a_picture() {
      let url = format!(
         "data:image/png;base64,{}",
         base64::engine::general_purpose::STANDARD.encode(png(2, 2))
      );
      let picture = load(&url, Path::new("."), share(1)).expect("loads");
      assert_eq!((picture.width, picture.height), (2, 2));
      assert!(load("data:image/png,raw", Path::new("."), share(1)).is_err());
   }

   #[test]
   fn files_stay_in_the_themes_folder() {
      let root = std::env::temp_dir().join(format!("sunbird-picture-{}", std::process::id()));
      let dir = root.join("themes");
      fs::create_dir_all(dir.join("pics")).expect("themes dir");
      fs::write(dir.join("in.png"), png(2, 1)).expect("write");
      fs::write(dir.join("pics").join("in.png"), png(2, 1)).expect("write");
      fs::write(root.join("out.png"), png(2, 1)).expect("write");
      assert!(load("in.png", &dir, share(1)).is_ok());
      assert!(load("pics/in.png", &dir, share(1)).is_ok());
      assert!(load("../out.png", &dir, share(1)).is_err());
      assert!(load("pics/../in.png", &dir, share(1)).is_err());
      assert!(load(&root.join("out.png").to_string_lossy(), &dir, share(1)).is_err());
      assert!(load("nope.png", &dir, share(1)).is_err());
      for name in [
         r"\\host\share\a.png",
         "//host/share/a.png",
         "C:/a.png",
         "in.png:zone",
      ] {
         assert!(read_contained(&dir, name).is_err(), "{name}");
      }
      let _ = fs::remove_dir_all(&root);
   }

   #[test]
   fn other_files_are_refused() {
      assert!(decode(b"GIF89a....").is_err());
      assert!(decode(b"\x89PNG\r\n\x1a\n broken").is_err());
   }

   #[test]
   fn big_pictures_shrink_by_whole_steps() {
      let picture = Picture {
         width:  MAX_SIDE * 2 + 1,
         height: 2,
         rgba:   vec![200; (MAX_SIDE as usize * 2 + 1) * 2 * 4],
      };
      let small = shrink(picture, share(1));
      assert_eq!((small.width, small.height), (2731, 1));
      assert_eq!(small.rgba.len(), 2731 * 4);
      assert!(small.rgba.iter().all(|&sample| sample == 200));
   }

   /// A `width` by `height` picture of one color.
   fn plain(width: u32, height: u32, color: [u8; 4]) -> Picture {
      Picture {
         width,
         height,
         rgba: color.repeat(width as usize * height as usize),
      }
   }

   #[test]
   fn pictures_loaded_together_share_one_square() {
      for count in 1..=9 {
         assert!(share(count) * count as u64 <= u64::from(MAX_SIDE).pow(2));
      }
      // 2048x1024 is over a ninth of the square, 1365x682 under it.
      let small = shrink(plain(MAX_SIDE, MAX_SIDE / 2, [7; 4]), share(9));
      assert_eq!((small.width, small.height), (1365, 682));
      let alone = shrink(plain(MAX_SIDE, MAX_SIDE / 2, [7; 4]), share(1));
      assert_eq!((alone.width, alone.height), (MAX_SIDE, MAX_SIDE / 2));
   }

   #[test]
   fn pictures_pack_into_one() {
      let alone = plain(3, 2, [1, 2, 3, 4]);
      assert_eq!(pack(vec![alone.clone()]), (alone, vec![[0, 0, 3, 2]]));
      let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 128]];
      let (atlas, rects) = pack(vec![
         plain(4, 2, colors[0]),
         plain(3, 5, colors[1]),
         plain(1, 1, colors[2]),
      ]);
      assert_eq!(rects.len(), 3);
      for (i, (&[left, top, width, height], color)) in rects.iter().zip(colors).enumerate() {
         assert!(left + width <= atlas.width && top + height <= atlas.height);
         for &[other_left, other_top, other_width, other_height] in &rects[i + 1..] {
            let apart = left + width <= other_left
               || other_left + other_width <= left
               || top + height <= other_top
               || other_top + other_height <= top;
            assert!(apart, "{rects:?}");
         }
         let corner = ((top + height - 1) * atlas.width + left + width - 1) as usize * 4;
         assert_eq!(atlas.rgba[corner..corner + 4], color);
      }
      assert_eq!(rects[1][2..], [3, 5]);
   }

   #[test]
   fn pictures_too_big_together_shrink_together() {
      assert!(place(&[(MAX_SIDE, MAX_SIDE), (MAX_SIDE, 1)]).is_none());
      let wide = || plain(MAX_SIDE, MAX_SIDE / 2 + 1, [9, 9, 9, 255]);
      let (atlas, rects) = pack(vec![wide(), wide(), plain(2, 2, [1, 1, 1, 255])]);
      assert!(atlas.width <= MAX_SIDE && atlas.height <= MAX_SIDE);
      assert_eq!(rects[0][2..], [MAX_SIDE / 2, MAX_SIDE / 4]);
      assert_eq!(rects[2][2..], [1, 1]);
   }
}
