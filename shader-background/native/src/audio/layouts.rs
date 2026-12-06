//! How ALSA, `libpulse` and `libpipewire` describe what Discord plays on
//! Linux, read without their headers. Kept apart from the hooks so its tests
//! run on every platform.

use super::{
   Format,
   Sample,
   copy,
};

/// The sample of an ALSA `snd_pcm_format_t`, for the formats a stream can be
/// read in.
pub const fn alsa_sample(format: i32) -> Option<Sample> {
   const S16_LE: i32 = 2;
   const S32_LE: i32 = 10;
   const FLOAT_LE: i32 = 14;
   match format {
      S16_LE => Some(Sample::Int16),
      S32_LE => Some(Sample::Int32),
      FLOAT_LE => Some(Sample::Float),
      _ => None,
   }
}

/// Bytes of a `pa_sample_spec` that matter: its format, rate and channels.
pub const PULSE_SPEC: usize = 9;

/// A `pa_stream`'s format from its `pa_sample_spec`.
pub fn pulse_format(spec: &[u8; PULSE_SPEC]) -> Result<Format, String> {
   const S16LE: i32 = 3;
   const FLOAT32LE: i32 = 5;
   const S32LE: i32 = 7;
   let format = i32::from_ne_bytes([spec[0], spec[1], spec[2], spec[3]]);
   let rate = u32::from_ne_bytes([spec[4], spec[5], spec[6], spec[7]]);
   let sample = match format {
      S16LE => Sample::Int16,
      FLOAT32LE => Sample::Float,
      S32LE => Sample::Int32,
      _ => return Err(format!("samples in PulseAudio format {format}")),
   };
   Format::new(sample, usize::from(spec[8]), rate)
}

/// Whether a `pw_stream`'s `media.class` is one that plays sound.
pub fn plays_sound(class: &[u8]) -> bool {
   class.starts_with(b"Stream/Output/Audio")
}

/// The samples of a `pw_buffer`.
#[derive(Debug, PartialEq, Eq)]
pub struct Block {
   pub at:     usize,
   pub len:    usize,
   /// Bytes per frame, 0 when the stream didn't say.
   pub stride: usize,
   /// The chunk is flagged as silence.
   pub empty:  bool,
}

/// Where the samples of the `pw_buffer` at `buffer` are: its first data
/// plane, within the chunk its stream filled. Every struct is read through
/// [`copy`], so a buffer that isn't one gives `None`.
pub fn pipewire_block(buffer: usize) -> Option<Block> {
   const EMPTY: u32 = 1 << 1;
   // `struct pw_buffer` starts with its `struct spa_buffer *`.
   let spa = word(read::<8>(buffer)?, 0);
   // `struct spa_buffer { u32 n_metas, n_datas; spa_meta *metas; spa_data
   // *datas; }`.
   let head = read::<24>(spa)?;
   if half(head, 4) == 0 {
      return None;
   }
   // `struct spa_data { u32 type, flags; i64 fd; u32 mapoffset, maxsize;
   // void *data; spa_chunk *chunk; }`.
   let data = read::<40>(word(head, 16))?;
   let max = usize::try_from(half(data, 20)).ok()?;
   let (at, chunk) = (word(data, 24), word(data, 32));
   if at == 0 || max == 0 {
      return None;
   }
   // `struct spa_chunk { u32 offset, size; i32 stride, flags; }`.
   let chunk = read::<16>(chunk)?;
   let offset = usize::try_from(half(chunk, 0)).ok()? % max;
   let size = usize::try_from(half(chunk, 4)).ok()?;
   Some(Block {
      at:     at.checked_add(offset)?,
      len:    size.min(max - offset),
      stride: usize::try_from(half(chunk, 8)).ok()?,
      empty:  half(chunk, 12) & EMPTY != 0,
   })
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
   let mut bytes = [0u8; N];
   (at != 0 && copy(at, &mut bytes)).then_some(bytes)
}

/// The pointer at `at` in `bytes`. The structs are laid out for 64-bit
/// pointers.
fn word<const N: usize>(bytes: [u8; N], at: usize) -> usize {
   const { assert!(size_of::<usize>() == 8) };
   let mut word = [0u8; 8];
   word.copy_from_slice(&bytes[at..at + 8]);
   usize::from_ne_bytes(word)
}

fn half<const N: usize>(bytes: [u8; N], at: usize) -> u32 {
   u32::from_ne_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

#[cfg(test)]
mod tests {
   use super::*;

   #[test]
   fn alsa_and_pulse_formats_name_their_samples() {
      assert_eq!(alsa_sample(14), Some(Sample::Float));
      assert_eq!(alsa_sample(2), Some(Sample::Int16));
      assert_eq!(alsa_sample(6), None, "24-bit");
      let spec = |format: i32, channels: u8| {
         let mut spec = [0u8; PULSE_SPEC];
         spec[0..4].copy_from_slice(&format.to_ne_bytes());
         spec[4..8].copy_from_slice(&48_000u32.to_ne_bytes());
         spec[8] = channels;
         pulse_format(&spec)
      };
      let voices = spec(3, 2).expect("16-bit stereo");
      assert_eq!(
         (voices.sample, voices.channels, voices.rate),
         (Sample::Int16, 2, 48_000)
      );
      assert_eq!(spec(5, 1).map(|format| format.sample), Ok(Sample::Float));
      assert!(spec(0, 2).is_err(), "8-bit");
      assert!(spec(3, 0).is_err(), "no channels");
   }

   #[test]
   fn only_audio_output_streams_play_sound() {
      assert!(plays_sound(b"Stream/Output/Audio"));
      assert!(!plays_sound(b"Stream/Input/Audio"), "the microphone");
      assert!(!plays_sound(b"Stream/Input/Video"), "a screen capture");
   }

   /// A `spa_chunk`, `spa_data`, `spa_buffer` and `pw_buffer` pointing at
   /// `samples`.
   #[repr(C)]
   struct Buffers {
      chunk:  [u32; 4],
      data:   [u64; 5],
      spa:    [u64; 3],
      buffer: [u64; 4],
   }

   #[expect(
      clippy::unnecessary_box_returns,
      reason = "the structs point at each other, so they can't move"
   )]
   fn fake(samples: &[u8], offset: u32, size: u32, stride: u32) -> Box<Buffers> {
      let mut buffers = Box::new(Buffers {
         chunk:  [offset, size, stride, 0],
         data:   [0; 5],
         spa:    [0; 3],
         buffer: [0; 4],
      });
      let max = u64::try_from(samples.len()).expect("small");
      buffers.data = [
         0,
         0,
         max << 32,
         samples.as_ptr().addr() as u64,
         (&raw const buffers.chunk).addr() as u64,
      ];
      buffers.spa = [1 << 32, 0, (&raw const buffers.data).addr() as u64];
      buffers.buffer[0] = (&raw const buffers.spa).addr() as u64;
      buffers
   }

   #[test]
   fn a_pipewire_buffer_points_at_its_chunk() {
      let samples = [0u8; 64];
      let at = samples.as_ptr().addr();
      let buffers = fake(&samples, 8, 32, 8);
      let block = pipewire_block((&raw const buffers.buffer).addr());
      assert_eq!(
         block,
         Some(Block {
            at:     at + 8,
            len:    32,
            stride: 8,
            empty:  false,
         })
      );
      // The offset wraps around the data, and the size stops at its end.
      let buffers = fake(&samples, 64 + 48, 32, 4);
      let block = pipewire_block((&raw const buffers.buffer).addr()).expect("a block");
      assert_eq!((block.at, block.len), (at + 48, 16));
   }

   #[test]
   fn a_pipewire_buffer_that_isnt_one_reads_as_nothing() {
      assert_eq!(pipewire_block(0), None);
      assert_eq!(pipewire_block(16), None);
      let samples = [0u8; 64];
      let mut buffers = fake(&samples, 0, 64, 8);
      buffers.spa[0] = 0;
      assert_eq!(
         pipewire_block((&raw const buffers.buffer).addr()),
         None,
         "no data plane"
      );
   }
}
