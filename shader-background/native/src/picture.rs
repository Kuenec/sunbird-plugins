//! The picture a theme's `@image` names, which its background shader reads
//! with `sunbird_image`. It comes from a file in the themes folder or a
//! `data:` URL, is decoded from PNG or JPEG to RGBA, and shrinks to fit what
//! every GPU can read.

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
/// lead out of it.
pub fn load(image: &str, dir: &Path) -> Result<Picture, String> {
   let bytes = match image.strip_prefix("data:") {
      Some(url) => from_data_url(url)?,
      None => read_contained(dir, image)?,
   };
   decode(&bytes).map(shrink)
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

/// Shrinks `picture` by a whole factor until its longest side fits
/// [`MAX_SIDE`], each pixel the mean of the block it stands for.
fn shrink(picture: Picture) -> Picture {
   let longest = picture.width.max(picture.height);
   if longest <= MAX_SIDE {
      return picture;
   }
   let factor = longest.div_ceil(MAX_SIDE) as usize;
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
      let picture = load(&url, Path::new(".")).expect("loads");
      assert_eq!((picture.width, picture.height), (2, 2));
      assert!(load("data:image/png,raw", Path::new(".")).is_err());
   }

   #[test]
   fn files_stay_in_the_themes_folder() {
      let root = std::env::temp_dir().join(format!("sunbird-picture-{}", std::process::id()));
      let dir = root.join("themes");
      fs::create_dir_all(dir.join("pics")).expect("themes dir");
      fs::write(dir.join("in.png"), png(2, 1)).expect("write");
      fs::write(dir.join("pics").join("in.png"), png(2, 1)).expect("write");
      fs::write(root.join("out.png"), png(2, 1)).expect("write");
      assert!(load("in.png", &dir).is_ok());
      assert!(load("pics/in.png", &dir).is_ok());
      assert!(load("../out.png", &dir).is_err());
      assert!(load("pics/../in.png", &dir).is_err());
      assert!(load(&root.join("out.png").to_string_lossy(), &dir).is_err());
      assert!(load("nope.png", &dir).is_err());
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
      let small = shrink(picture);
      assert_eq!((small.width, small.height), (2731, 1));
      assert_eq!(small.rgba.len(), 2731 * 4);
      assert!(small.rgba.iter().all(|&sample| sample == 200));
   }
}
