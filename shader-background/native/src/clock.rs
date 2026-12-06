//! The local date and time a background shader reads as `sunbird.date`,
//! laid out like Shadertoy's `iDate` so that ported shaders keep working:
//! the year, the month from 0, the day of the month from 1, and the seconds
//! since local midnight.

/// This moment in the user's time zone.
#[cfg(windows)]
#[must_use]
pub fn date() -> [f32; 4] {
   /// `SYSTEMTIME`.
   #[repr(C)]
   #[derive(Default)]
   struct SystemTime {
      year:    u16,
      month:   u16,
      weekday: u16,
      day:     u16,
      hour:    u16,
      minute:  u16,
      second:  u16,
      millis:  u16,
   }

   #[link(name = "kernel32")]
   unsafe extern "system" {
      fn GetLocalTime(time: *mut SystemTime);
   }

   let mut now = SystemTime::default();
   // SAFETY: `now` is a writable `SYSTEMTIME`.
   unsafe { GetLocalTime(&raw mut now) };
   // At most 1439, as a `u16` holds.
   let minutes = now.hour * 60 + now.minute;
   let seconds =
      f32::from(minutes).mul_add(60.0, f32::from(now.second) + f32::from(now.millis) / 1000.0);
   [
      f32::from(now.year),
      f32::from(now.month.saturating_sub(1)),
      f32::from(now.day),
      seconds,
   ]
}

/// This moment in the user's time zone, or zeros when the C library can't
/// tell.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[must_use]
#[expect(
   clippy::cast_precision_loss,
   reason = "calendar fields, seconds in a day and nanoseconds in a second are far below 2^24"
)]
pub fn date() -> [f32; 4] {
   let mut now = libc::timespec {
      tv_sec:  0,
      tv_nsec: 0,
   };
   // SAFETY: `tm` is integers and a pointer, all valid as zeros.
   let mut local: libc::tm = unsafe { std::mem::zeroed() };
   // SAFETY: both are valid out pointers; `localtime_r` is the thread-safe
   // one.
   let known = unsafe {
      libc::clock_gettime(libc::CLOCK_REALTIME, &raw mut now) == 0
         && !libc::localtime_r(&raw const now.tv_sec, &raw mut local).is_null()
   };
   if !known {
      return [0.0; 4];
   }
   let seconds =
      (local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec) as f32 + now.tv_nsec as f32 / 1.0e9;
   [
      (local.tm_year + 1900) as f32,
      local.tm_mon as f32,
      local.tm_mday as f32,
      seconds,
   ]
}

#[cfg(test)]
mod tests {
   #[test]
   fn the_date_is_a_plausible_local_moment() {
      let [year, month, day, seconds] = super::date();
      assert!((2024.0..2200.0).contains(&year), "{year}");
      assert!((0.0..=11.0).contains(&month), "{month}");
      assert!((1.0..=31.0).contains(&day), "{day}");
      assert!((0.0..86_401.0).contains(&seconds), "{seconds}");
      assert_eq!(month.fract(), 0.0);
   }
}
