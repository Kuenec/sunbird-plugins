//! Pointer, button and focus state for the window a Vulkan swapchain presents.

/// A window GPUI draws into: a `wl_surface` proxy's address, or an `X11`
/// window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Window {
   Wayland(usize),
   X11(u32),
}

/// What a shader reads of the pointer and focus over one window.
pub struct Input {
   /// The pointer's last place over the window, in its pixels.
   pub mouse:   Option<[f32; 2]>,
   /// Whether the left button is held over it.
   pub down:    bool,
   pub focused: bool,
   /// Its pixels per logical pixel.
   pub scale:   f32,
}

impl Default for Input {
   /// What shaders read when the window is unknown: the pointer in the
   /// middle and the window focused.
   fn default() -> Self {
      Self {
         mouse:   None,
         down:    false,
         focused: true,
         scale:   1.0,
      }
   }
}

/// Reads the state Sunbird tracks through GPUI's Wayland and XCB event paths.
pub fn read(window: Window) -> Input {
   let what = match window {
      Window::Wayland(surface) => format!("window-input:wayland:{surface}"),
      Window::X11(id) => format!("window-input:x11:{id}"),
   };
   crate::query(&what)
      .as_deref()
      .and_then(parse)
      .unwrap_or_default()
}

fn parse(reply: &str) -> Option<Input> {
   let flag = |word| {
      match word {
         "0" => Some(false),
         "1" => Some(true),
         _ => None,
      }
   };
   let number = |word: &str| word.parse::<f32>().ok().filter(|n| n.is_finite());
   let mut fields = reply.split(',');
   let first = fields.next()?;
   let mouse = match first {
      "none" => None,
      x => Some([number(x)?, number(fields.next()?)?]),
   };
   let down = flag(fields.next()?)?;
   let focused = flag(fields.next()?)?;
   let scale = number(fields.next()?)?;
   (scale > 0.0 && fields.next().is_none()).then_some(Input {
      mouse,
      down,
      focused,
      scale,
   })
}

#[cfg(test)]
mod tests {
   use super::*;

   #[test]
   fn decodes_window_input() {
      let held = parse("-4.5,12,1,0,1.25").unwrap();
      assert_eq!(held.mouse, Some([-4.5, 12.0]));
      assert!(held.down);
      assert!(!held.focused);
      assert_eq!(held.scale, 1.25);
      let absent = parse("none,0,1,2").unwrap();
      assert!(absent.mouse.is_none());
      assert!(absent.focused);
      for bad in ["none,1,2,1", "0,2,1,1", "none,0,1,NaN", "none,0,1,1,extra"] {
         assert!(parse(bad).is_none());
      }
   }
}
