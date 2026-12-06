//! What Discord plays, for background shaders to move with: how loud it is
//! and how that splits between low, middle and high sounds. It is read from
//! the samples Discord hands to the system's sound API, so the voices of a
//! call, a stream and Discord's own sounds all count. Nothing is hooked or
//! read until a theme's shader names `sunbird.audio`.
//!
//! [`wasapi`] finds the blocks on Windows and [`linux`] in ALSA, `libpulse`
//! and `libpipewire`, and both hand them to [`measure`].

#[cfg(any(target_os = "linux", test))] mod layouts;
#[cfg(target_os = "linux")] mod linux;
#[cfg(windows)] mod wasapi;

use std::{
   cell::RefCell,
   sync::{
      Mutex,
      MutexGuard,
      OnceLock,
      PoisonError,
      atomic::{
         AtomicBool,
         AtomicU32,
         AtomicU64,
         Ordering,
      },
   },
   time::Instant,
};

#[cfg(target_os = "linux")] use linux::install;
#[cfg(windows)] use wasapi::install;

#[cfg(windows)] use crate::copy_memory as copy;

/// How a stream stores its samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sample {
   Float,
   Int16,
   Int32,
}

impl Sample {
   /// Bytes in one sample.
   const fn width(self) -> usize {
      match self {
         Self::Int16 => 2,
         Self::Float | Self::Int32 => 4,
      }
   }

   const fn name(self) -> &'static str {
      match self {
         Self::Float => "float",
         Self::Int16 => "16-bit",
         Self::Int32 => "32-bit",
      }
   }

   /// A sample from its little-endian bytes, 1 at full scale. `None` for a
   /// float that can't be sound.
   #[expect(
      clippy::cast_precision_loss,
      reason = "a level doesn't need the low bits"
   )]
   fn read(self, bytes: &[u8]) -> Option<f32> {
      match self {
         Self::Float => {
            let sample = f32::from_le_bytes(bytes.try_into().ok()?);
            (sample.is_finite() && sample.abs() <= 64.0).then_some(sample)
         },
         Self::Int16 => Some(f32::from(i16::from_le_bytes(bytes.try_into().ok()?)) / 32_768.0),
         Self::Int32 => Some(i32::from_le_bytes(bytes.try_into().ok()?) as f32 / 2_147_483_648.0),
      }
   }
}

/// A stream's format, as far as reading samples goes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Format {
   sample:    Sample,
   channels:  usize,
   rate:      u32,
   /// One-pole low-pass coefficients for the edges between lows and mids,
   /// and between mids and highs, at the stream's rate.
   low_edge:  f32,
   high_edge: f32,
}

impl Format {
   /// `channels` of `sample` at `rate` hertz, or why a stream can't have
   /// that.
   #[expect(
      clippy::cast_possible_truncation,
      reason = "filter coefficients are between 0 and 1"
   )]
   fn new(sample: Sample, channels: usize, rate: u32) -> Result<Self, String> {
      if channels == 0 || channels > 32 || rate == 0 {
         return Err(format!("{channels} channels at {rate} Hz"));
      }
      let edge =
         |hz: f32| (1.0 - (-std::f64::consts::TAU * f64::from(hz) / f64::from(rate)).exp()) as f32;
      Ok(Self {
         sample,
         channels,
         rate,
         low_edge: edge(LOW_EDGE_HZ),
         high_edge: edge(HIGH_EDGE_HZ),
      })
   }

   /// Bytes in one frame, a sample for each channel.
   const fn frame_bytes(&self) -> usize {
      self.channels * self.sample.width()
   }
}

/// Where the lows end and the highs start, in hertz.
const LOW_EDGE_HZ: f32 = 250.0;
const HIGH_EDGE_HZ: f32 = 2500.0;
/// Seconds a level takes to fall to about a third once the sound stops.
const RELEASE_SECS: f32 = 0.15;
/// The quietest sound that still counts, and how many decibels above it a
/// level reaches 1.
const FLOOR_DB: f32 = -60.0;
const RANGE_DB: f32 = 50.0;
/// Blocks in a row a stream may fail to read as its samples before it's
/// left out.
const BAD_LIMIT: u32 = 50;
/// Blocks in a row a stream whose format is guessed may fail to read as
/// float before it's read as 16-bit.
const GUESS_LIMIT: u32 = 3;
/// Formats a backend remembers per table, the one unused longest forgotten
/// first.
const KEPT: usize = 32;
/// Channels of a stream that are measured, enough for 7.1. Any past them
/// are left out.
const MEASURED: usize = 8;

static LISTENING: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static INSTALLER: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);
/// The four levels as `f32` bits, and when they were last raised in
/// microseconds after [`EPOCH`].
static LEVELS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static RAISED: AtomicU64 = AtomicU64::new(0);
/// Held to raise or read the levels, so they go with when they were raised.
static RAISING: Mutex<()> = Mutex::new(());
static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Objects' addresses with what a backend learned about each, the one unused
/// longest forgotten first past [`KEPT`].
struct Known<T>(Mutex<Vec<(usize, T)>>);

impl<T: Clone> Known<T> {
   const fn new() -> Self {
      Self(Mutex::new(Vec::new()))
   }

   fn lock(&self) -> MutexGuard<'_, Vec<(usize, T)>> {
      self.0.lock().unwrap_or_else(PoisonError::into_inner)
   }

   /// What `read` makes of what was noted for the object at `at`. Read last,
   /// it's forgotten last, so a stream that keeps playing stays known.
   fn read<R>(&self, at: usize, read: impl FnOnce(&T) -> R) -> Option<R> {
      let mut known = self.lock();
      let index = known.iter().position(|(object, _)| *object == at)?;
      let entry = known.remove(index);
      let value = read(&entry.1);
      known.push(entry);
      drop(known);
      Some(value)
   }

   fn get(&self, at: usize) -> Option<T> {
      self.read(at, T::clone)
   }

   /// Notes `value` for the object at `at`, replacing what an object there
   /// before had.
   fn note(&self, at: usize, value: T) {
      let mut known = self.lock();
      known.retain(|(object, _)| *object != at);
      if known.len() >= KEPT {
         drop(known.remove(0));
      }
      known.push((at, value));
   }

   fn forget(&self, at: usize) {
      self.lock().retain(|(object, _)| *object != at);
   }
}

/// A channel's low-passes, at the edges between lows and mids and between
/// mids and highs.
#[derive(Clone, Copy)]
struct Filters {
   low:   f32,
   lower: f32,
}

/// A stream's format and each channel's filters, and whether it reads as it
/// should.
struct Stream {
   key:      usize,
   format:   Format,
   channels: [Filters; MEASURED],
   bad:      u32,
}

impl Stream {
   const fn new(key: usize, format: Format) -> Self {
      Self {
         key,
         format,
         channels: [Filters {
            low:   0.0,
            lower: 0.0,
         }; MEASURED],
         bad: 0,
      }
   }
}

thread_local! {
   /// The streams rendered on this thread.
   static STREAMS: RefCell<Vec<Stream>> = const { RefCell::new(Vec::new()) };
}

/// Starts or stops reading Discord's sound for a shader that uses it. The
/// hooks go in the first time and stay, passing calls through while off.
pub fn listen(on: bool) {
   LISTENING.store(on, Ordering::Release);
   if !on || STARTED.swap(true, Ordering::AcqRel) {
      return;
   }
   let spawned = std::thread::Builder::new()
      .name("sunbird-theme-audio".to_owned())
      .spawn(|| {
         if let Err(err) = crate::guard(Err("installing panicked".to_owned()), install) {
            warn!("theme shader: {err}, sunbird.audio stays at 0");
            // As when no output was there at the start: the next shader that
            // reads the sound tries again.
            #[cfg(target_os = "linux")]
            STARTED.store(false, Ordering::Release);
            #[cfg(windows)]
            if !wasapi::attached() {
               STARTED.store(false, Ordering::Release);
            }
         }
      });
   match spawned {
      #[cfg(target_os = "linux")]
      Ok(thread) => *INSTALLER.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread),
      #[cfg(windows)]
      Ok(_) => {},
      Err(err) => {
         STARTED.store(false, Ordering::Release);
         warn!("theme shader: starting the audio thread: {err}");
      },
   }
}

/// Let the last install finish before Sunbird removes its hooks.
#[cfg(target_os = "linux")]
pub fn finish_install() {
   let installer = INSTALLER
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .take();
   if let Some(thread) = installer {
      let _ = thread.join();
   }
}

/// Forgets the hooks of an earlier start, which Sunbird took off, so the
/// next shader reading the sound hooks again.
pub fn forget_hooks() {
   #[cfg(windows)]
   wasapi::forget_hooks();
   #[cfg(target_os = "linux")]
   linux::forget_hooks();
   STARTED.store(false, Ordering::Release);
}

/// Whether a shader reads the sound, so the hooks should.
fn listening() -> bool {
   LISTENING.load(Ordering::Relaxed)
}

/// This moment's levels, falling since the last sound.
pub fn levels() -> [f32; 4] {
   if !LISTENING.load(Ordering::Acquire) {
      return [0.0; 4];
   }
   let _raising = RAISING.lock().unwrap_or_else(PoisonError::into_inner);
   let fall = fall_since(RAISED.load(Ordering::Acquire));
   LEVELS
      .each_ref()
      .map(|level| f32::from_bits(level.load(Ordering::Acquire)) * fall)
}

fn micros() -> u64 {
   let epoch = EPOCH.get_or_init(Instant::now);
   u64::try_from(epoch.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// How much of a level is left since it was raised at `raised`.
#[expect(
   clippy::cast_precision_loss,
   reason = "the fall only needs about a millisecond"
)]
fn fall_since(raised: u64) -> f32 {
   let seconds = micros().saturating_sub(raised) as f32 / 1.0e6;
   (-seconds / RELEASE_SECS).exp()
}

/// Mean squares to a level from 0 to 1, on a decibel scale.
fn level(mean_square: f32) -> f32 {
   let db = 10.0 * (mean_square + 1.0e-12).log10();
   ((db - FLOOR_DB) / RANGE_DB).clamp(0.0, 1.0)
}

/// Raises the levels to a block's, keeping what is left of louder ones.
fn publish(mean_squares: [f32; 4]) {
   // Two streams can play on threads of their own, and a quiet block must not
   // write over what a loud one raised in between.
   let _raising = RAISING.lock().unwrap_or_else(PoisonError::into_inner);
   let now = micros();
   let fall = fall_since(RAISED.load(Ordering::Acquire));
   for (slot, mean_square) in LEVELS.iter().zip(mean_squares) {
      let kept = f32::from_bits(slot.load(Ordering::Acquire)) * fall;
      slot.store(level(mean_square).max(kept).to_bits(), Ordering::Release);
   }
   RAISED.store(now, Ordering::Release);
}

/// Measures the `frames` stream `key` wrote at `at` in `format`, and
/// returns how many of its blocks in a row didn't read as that. A `silent`
/// block is one the system was told to play as silence.
fn measure(key: usize, at: usize, frames: usize, silent: bool, format: Format) -> u32 {
   // A thread on its way out has no streams left, where `with` would panic
   // inside the hooked call.
   let measured = STREAMS.try_with(|cell| {
      let Ok(mut streams) = cell.try_borrow_mut() else {
         return 0;
      };
      let found = streams.iter().position(|stream| stream.key == key);
      let index = match found {
         Some(index) if streams[index].format == format => index,
         _ => {
            // A new stream, or a new one where an old one was.
            if let Some(index) = found {
               streams.remove(index);
            }
            if streams.len() >= 8 {
               streams.remove(0);
            }
            info!(
               "theme shader: reading a sound stream, {} channels of {} samples at {} Hz",
               format.channels,
               format.sample.name(),
               format.rate,
            );
            streams.push(Stream::new(key, format));
            streams.len() - 1
         },
      };
      let stream = &mut streams[index];
      if stream.bad >= BAD_LIMIT || frames == 0 {
         return stream.bad;
      }
      if silent {
         publish([0.0; 4]);
         return stream.bad;
      }
      if let Some(mean_squares) = analyze(stream, at, frames) {
         stream.bad = 0;
         publish(mean_squares);
      } else {
         stream.bad += 1;
         if stream.bad == BAD_LIMIT {
            info!(
               "theme shader: a sound stream doesn't read as {} samples, left out",
               format.sample.name()
            );
         }
      }
      stream.bad
   });
   measured.unwrap_or(0)
}

/// The mean squares of a block: all of it, its lows, mids and highs, each
/// channel's averaged. `None` when it doesn't read as the stream's samples.
#[expect(
   clippy::cast_precision_loss,
   reason = "samples in one block are far below 2^24"
)]
#[expect(
   clippy::suboptimal_flops,
   reason = "without FMA, mul_add is a libm call per sample on Discord's audio thread"
)]
fn analyze(stream: &mut Stream, at: usize, frames: usize) -> Option<[f32; 4]> {
   const CHUNK: usize = 2048;
   let format = stream.format;
   let width = format.sample.width();
   let frame_bytes = format.frame_bytes();
   if frame_bytes == 0 || frame_bytes > CHUNK {
      return None;
   }
   let total = frames.checked_mul(frame_bytes)?;
   let per_chunk = CHUNK / frame_bytes * frame_bytes;
   let mut bytes = [0u8; CHUNK];
   let mut sums = [0.0f32; 4];
   let mut done = 0;
   while done < total {
      let count = per_chunk.min(total - done);
      // What a stream hands over is only read where the system says it is.
      if !copy(at.checked_add(done)?, &mut bytes[..count]) {
         return None;
      }
      for frame in bytes[..count].chunks_exact(frame_bytes) {
         // Channels are measured apart: two that cancel out when added both
         // still play.
         for (sample, filters) in frame.chunks_exact(width).zip(&mut stream.channels) {
            let sample = format.sample.read(sample)?;
            filters.low += format.low_edge * (sample - filters.low);
            filters.lower += format.high_edge * (sample - filters.lower);
            let mid = filters.lower - filters.low;
            let high = sample - filters.lower;
            sums[0] += sample * sample;
            sums[1] += filters.low * filters.low;
            sums[2] += mid * mid;
            sums[3] += high * high;
         }
      }
      done += count;
   }
   // At most `total` samples, which didn't overflow.
   let samples = (frames * format.channels.min(MEASURED)) as f32;
   Some(sums.map(|sum| sum / samples))
}

#[cfg(target_os = "linux")]
fn copy(from: usize, to: &mut [u8]) -> bool {
   let local = libc::iovec {
      iov_base: to.as_mut_ptr().cast(),
      iov_len:  to.len(),
   };
   let remote = libc::iovec {
      iov_base: std::ptr::without_provenance_mut(from),
      iov_len:  to.len(),
   };
   // SAFETY: `to` is writable for its length, and process_vm_readv checks
   // the source range instead of faulting.
   let read = unsafe {
      libc::process_vm_readv(libc::getpid(), &raw const local, 1, &raw const remote, 1, 0)
   };
   usize::try_from(read).is_ok_and(|read| read == to.len())
}

#[cfg(test)]
mod tests {
   use super::*;

   pub const RATE: u32 = 48_000;

   pub fn tone(hz: f32, frames: usize) -> impl Iterator<Item = f32> {
      (0..frames).flat_map(move |i| {
         #[expect(clippy::cast_precision_loss, reason = "test frame counts are small")]
         let s = 0.5 * (std::f32::consts::TAU * hz * i as f32 / RATE as f32).sin();
         [s, s]
      })
   }

   /// A 900 Hz stereo tone as 16-bit samples.
   pub fn voices(frames: usize) -> Vec<u8> {
      #[expect(clippy::cast_possible_truncation, reason = "the tone stays within 0.5")]
      tone(900.0, frames)
         .flat_map(|s| ((s * 32_768.0) as i16).to_le_bytes())
         .collect()
   }

   pub fn stream(sample: Sample) -> Stream {
      Stream::new(1, Format::new(sample, 2, RATE).expect("stereo"))
   }

   /// The mean squares of `bytes`, once the filters settled on a first pass
   /// as a stream's would have.
   pub fn measured(stream: &mut Stream, bytes: &[u8]) -> Option<[f32; 4]> {
      let frames = bytes.len() / stream.format.frame_bytes();
      analyze(stream, bytes.as_ptr().addr(), frames)?;
      analyze(stream, bytes.as_ptr().addr(), frames)
   }

   fn bands(hz: f32) -> [f32; 4] {
      let bytes = tone(hz, 4800)
         .flat_map(f32::to_le_bytes)
         .collect::<Vec<u8>>();
      measured(&mut stream(Sample::Float), &bytes).expect("floats")
   }

   #[test]
   fn a_tone_lands_in_its_band() {
      let low = bands(80.0);
      assert!(low[1] > low[2] && low[1] > low[3], "{low:?}");
      let mid = bands(900.0);
      assert!(mid[2] > mid[1] && mid[2] > mid[3], "{mid:?}");
      let high = bands(9000.0);
      assert!(high[3] > high[1] && high[3] > high[2], "{high:?}");
      // A sine of amplitude 0.5 has a mean square of 0.125.
      assert!((mid[0] - 0.125).abs() < 0.01, "{mid:?}");
   }

   #[test]
   fn channels_in_opposite_phase_still_sound() {
      // The right channel is the left one turned over, silent once added.
      let bytes = tone(900.0, 4800)
         .enumerate()
         .flat_map(|(i, s)| if i % 2 == 0 { s } else { -s }.to_le_bytes())
         .collect::<Vec<u8>>();
      let mid = measured(&mut stream(Sample::Float), &bytes).expect("floats");
      assert!((mid[0] - 0.125).abs() < 0.01, "{mid:?}");
      assert!(mid[2] > mid[1] && mid[2] > mid[3], "{mid:?}");
   }

   #[test]
   fn integer_samples_read_like_float_ones() {
      let mid = measured(&mut stream(Sample::Int16), &voices(4800)).expect("16-bit");
      assert!((mid[0] - 0.125).abs() < 0.01, "{mid:?}");
      assert!(mid[2] > mid[1] && mid[2] > mid[3], "{mid:?}");
   }

   #[test]
   fn levels_span_the_decibel_range() {
      assert_eq!(level(0.0), 0.0);
      assert_eq!(level(1.0), 1.0);
      let speech = level(10.0f32.powf(-2.5));
      assert!((0.6..0.8).contains(&speech), "{speech}");
   }

   #[test]
   fn garbage_is_not_read_as_sound() {
      let bytes = [f32::NAN, 0.0, 1.0e9, 0.0]
         .into_iter()
         .flat_map(f32::to_le_bytes)
         .collect::<Vec<u8>>();
      assert!(measured(&mut stream(Sample::Float), &bytes).is_none());
   }

   #[test]
   fn a_block_past_mapped_memory_is_not_read() {
      assert!(analyze(&mut stream(Sample::Float), 16, 64).is_none());
   }

   #[test]
   fn streams_are_counted_bad_until_left_out() {
      let bytes = [f32::NAN; 8]
         .into_iter()
         .flat_map(f32::to_le_bytes)
         .collect::<Vec<u8>>();
      let format = Format::new(Sample::Float, 2, RATE).expect("stereo");
      let key = bytes.as_ptr().addr();
      let bad = (0..BAD_LIMIT + 5)
         .map(|_| measure(key, key, 4, false, format))
         .collect::<Vec<u32>>();
      assert_eq!(bad[0], 1);
      assert_eq!(bad.last().copied(), Some(BAD_LIMIT));
   }

   #[test]
   fn a_stream_still_read_is_not_forgotten() {
      let known = Known::new();
      for at in 1..=KEPT {
         known.note(at, at);
      }
      // The first one noted plays on, so the second is the one unused longest.
      assert_eq!(known.get(1), Some(1));
      known.note(KEPT + 1, KEPT + 1);
      assert_eq!(known.get(1), Some(1));
      assert_eq!(known.get(2), None);
   }
}
