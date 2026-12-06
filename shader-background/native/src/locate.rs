//! Finds what drawing under GPUI's clear needs in Discord's code, over the
//! index Sunbird built (see `Api::index`). Moved here from Sunbird's
//! `phoenix-sigs` so Sunbird carries no shader code.

use std::collections::HashMap;

use phoenix_sigs::{
   Found,
   index::{
      Index,
      Isa,
      Native,
      Op,
      Reg,
      Step,
      flow,
   },
   locate::mana_theme::scene_draw,
};

/// The one value in `found`, or how many there were.
fn one<T: Copy>(what: &str, found: &[T]) -> Found<T> {
   match found {
      [only] => Ok(*only),
      _ => Err(format!("{what} matched {} times", found.len())),
   }
}

/// The one distinct value in `found`, or how many there were.
fn only<T: Copy + Ord>(mut found: Vec<T>, what: &str) -> Found<T> {
   found.sort_unstable();
   found.dedup();
   one(what, &found)
}

/// The `DirectXRenderer` fields its `draw` clears with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DirectxClear {
   /// Byte offset of the tag of the damage rectangle `draw` redraws alone.
   pub damage:  usize,
   /// Byte offset of the render target view `draw` clears and draws into.
   pub target:  usize,
   /// Byte offset of its `ID3D11DeviceContext`.
   pub context: usize,
}

/// rax, rcx, rdx and r8 to r11, which a Win64 call may change.
const WIN64_VOLATILE: u32 = 0b1111_0000_0111;
/// Win64's first argument register.
const RCX: Reg = 1;
/// Win64's second argument register.
const RDX: Reg = 2;
/// `ID3D11DeviceContext::ClearRenderTargetView`'s vtable offset.
const CLEAR_TARGET_SLOT: isize = 50 * 8;
/// `ID3D11DeviceContext1::ClearView`'s vtable offset.
const CLEAR_VIEW_SLOT: isize = 132 * 8;

fn locate_clear(ix: &Index<'_>) -> Found<DirectxClear> {
   if !matches!(ix.isa, Isa::X86_64 { win64: true }) {
      return Err("Direct3D backgrounds require x86-64 Windows".to_owned());
   }
   directx_clear(&ix.func(scene_draw(ix)?.draw)?.steps())
}

/// How `DirectXRenderer::draw` clears.
///
/// The damage tag is an `Option` that `draw` tests before clearing: `None`
/// jumps ahead to clear the whole target with `ClearRenderTargetView`, `Some`
/// falls through to clear only that rectangle with `ClearView`. So the tag is
/// the 4-byte field of the renderer compared with 0 right before a branch
/// that jumps past a `ClearView` call only its fall-through reaches, to the
/// full clear, and the view is the renderer field in the view argument at
/// that test. Both clears go through the vtable of a COM object in a renderer
/// field. The context is the one the full clear is called through, which
/// `draw` reaches by a branch: the fall-through before it is a panic.
#[expect(clippy::too_many_lines, reason = "one walk over the draw's steps")]
fn directx_clear(steps: &[Step]) -> Found<DirectxClear> {
   let mut path = Path {
      regs:   [Held::Unknown; 16],
      passed: Vec::new(),
   };
   path.regs[usize::from(RCX)] = Held::Field(0);
   let mut incoming = HashMap::<usize, Path>::new();
   let mut ended = false;
   let mut tests = Vec::new();
   let mut compared = None;
   // The register a `ClearView` slot was loaded into, where, and the tests
   // passed on the way, until the next call.
   let mut slot = None::<(Reg, usize, Vec<(usize, bool)>)>;
   let mut partial = Vec::new();
   let mut full = Vec::new();
   let mut contexts = Vec::new();
   // The register a `ClearRenderTargetView` slot was loaded into, and the
   // views passed to those calls. Build 2498 keeps the view in a callee-saved
   // register and moves it into `rdx` only at each call.
   let mut full_slot = None::<Reg>;
   let mut views = Vec::new();
   for step in steps {
      let joined = incoming.remove(&step.at);
      if joined.is_some() || ended {
         slot = None;
         full_slot = None;
      }
      path.enter(joined, ended);
      ended = false;
      let test = std::mem::replace(&mut compared, path.zero_test(step.op));
      let mut slot_in = None;
      let mut full_in = None;
      match step.op {
         Op::Load {
            reg,
            base,
            offset,
            size: 8,
         } => {
            match (path.of(base), offset) {
               (Held::Vtable(context), CLEAR_TARGET_SLOT) => {
                  contexts.push(context);
                  full.push(step.at);
                  full_in = Some(reg);
               },
               (Held::Vtable(_), CLEAR_VIEW_SLOT) => slot_in = Some(reg),
               _ => {},
            }
         },
         Op::Branch(target) => {
            let mut taken = path.clone();
            if let Some((field, view)) = test {
               taken.passed.push((tests.len(), true));
               path.passed.push((tests.len(), false));
               tests.push(ZeroTest {
                  field,
                  view,
                  target,
               });
            }
            join(&mut incoming, target, &taken);
         },
         Op::Jump(target) => {
            join(&mut incoming, target, &path);
            ended = true;
         },
         Op::Ret => ended = true,
         _ => ended = matches!(step.native, Native::X86(iced_x86::Mnemonic::Ud2)),
      }
      if flow::calls(step) {
         if let Some((_, at, passed)) = slot.take() {
            partial.push((at, passed));
         }
         if full_slot.take().is_some()
            && let Held::Word(view) = path.of(RDX)
         {
            views.push(view);
         }
      }
      let clobbered = path.step(step);
      if slot
         .as_ref()
         .is_some_and(|&(reg, ..)| clobbered & 1 << reg != 0)
      {
         slot = None;
      }
      if full_slot.is_some_and(|reg| clobbered & 1 << reg != 0) {
         full_slot = None;
      }
      if let Some(reg) = slot_in {
         slot = Some((reg, step.at, path.passed.clone()));
      }
      if full_in.is_some() {
         full_slot = full_in;
      }
   }
   let (damage, tested) = splitting_test(steps, &tests, &partial, &full)?;
   views.sort_unstable();
   views.dedup();
   let target = match (views.as_slice(), tested) {
      ([view], _) => *view,
      ([], Some(view)) => view,
      ([], None) => return Err("renderer draw passes no view to its full clear".to_owned()),
      _ => return Err(format!("renderer draw clears {} different views", views.len())),
   };
   contexts.sort_unstable();
   contexts.dedup();
   let context = one("renderer device context", &contexts)?;
   let offset = |value: isize| usize::try_from(value).map_err(|err| err.to_string());
   let damage = offset(damage)?;
   // The draw hook writes the tag as a `u32`.
   if damage % 4 != 0 {
      return Err(format!(
         "the damage tag at +{damage:#x} isn't 4-byte aligned"
      ));
   }
   Ok(DirectxClear {
      damage,
      target: offset(target)?,
      context: offset(context)?,
   })
}

/// A renderer field `DirectXRenderer::draw` compares with 0 right before a
/// branch.
#[derive(Clone, Copy)]
struct ZeroTest {
   field:  isize,
   /// The renderer field in the view argument at the test.
   view:   Option<isize>,
   /// Where the branch jumps.
   target: usize,
}

/// The field and view of the one test whose fall-through reaches a `partial`
/// clear that its branch jumps past, and whose branch reaches a `full` clear.
///
/// The partial clear also falls back to the full one when it can't run, so
/// the full clear isn't reached by the branch alone: [`reaches`] follows it.
fn splitting_test(
   steps: &[Step],
   tests: &[ZeroTest],
   partial: &[(usize, Vec<(usize, bool)>)],
   full: &[usize],
) -> Found<(isize, Option<isize>)> {
   let mut splits = Vec::new();
   for (at, passed) in partial {
      for &(index, taken) in passed {
         if let Some(test) = tests.get(index)
            && !taken
            && *at < test.target
            && reaches(steps, test.target, full)
         {
            splits.push((test.field, test.view));
         }
      }
   }
   only(splits, "renderer damage test")
}

/// Whether some path from the step at `from` runs a step at one of `ends`,
/// up to where `draw` returns or traps.
fn reaches(steps: &[Step], from: usize, ends: &[usize]) -> bool {
   let index = steps
      .iter()
      .enumerate()
      .map(|(index, step)| (step.at, index))
      .collect::<HashMap<_, _>>();
   let mut seen = vec![false; steps.len()];
   let mut next = index.get(&from).copied().into_iter().collect::<Vec<_>>();
   while let Some(at) = next.pop() {
      let (Some(step), Some(seen)) = (steps.get(at), seen.get_mut(at)) else {
         continue;
      };
      if std::mem::replace(seen, true) {
         continue;
      }
      if ends.contains(&step.at) {
         return true;
      }
      let falls = match step.op {
         Op::Branch(target) => {
            next.extend(index.get(&target));
            true
         },
         Op::Jump(target) => {
            next.extend(index.get(&target));
            false
         },
         Op::Ret => false,
         _ => !matches!(step.native, Native::X86(iced_x86::Mnemonic::Ud2)),
      };
      if falls {
         next.push(at + 1);
      }
   }
   false
}

/// What a register holds in `DirectXRenderer::draw`, as far as it comes from
/// the renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
   Unknown,
   /// The renderer's address plus this.
   Field(isize),
   /// The word at the renderer's address plus this.
   Word(isize),
   /// The vtable of the COM object that word points to.
   Vtable(isize),
}

/// What the walk through `DirectXRenderer::draw` knows on one path.
#[derive(Clone)]
struct Path {
   regs:   [Held; 16],
   /// The damage tests passed, each with whether its branch was taken.
   passed: Vec<(usize, bool)>,
}

impl Path {
   fn of(&self, reg: Reg) -> Held {
      self
         .regs
         .get(usize::from(reg))
         .copied()
         .unwrap_or(Held::Unknown)
   }

   /// Applies the registers `step` writes, all of Win64's volatile ones for
   /// a call, and returns them.
   fn step(&mut self, step: &Step) -> u32 {
      let set = match step.op {
         Op::Load {
            reg,
            base,
            offset,
            size: 8,
         } => {
            let held = match self.of(base) {
               Held::Field(at) => Held::Word(at + offset),
               Held::Word(at) if offset == 0 => Held::Vtable(at),
               _ => Held::Unknown,
            };
            Some((reg, held))
         },
         Op::Offset { reg, base, offset } => {
            let held = match self.of(base) {
               Held::Field(at) => Held::Field(at + offset),
               _ => Held::Unknown,
            };
            Some((reg, held))
         },
         Op::Move { dst, src } => Some((dst, self.of(src))),
         _ => None,
      };
      let clobbered = step.writes | if flow::calls(step) { WIN64_VOLATILE } else { 0 };
      for (reg, held) in self.regs.iter_mut().enumerate() {
         if clobbered & 1 << reg != 0 {
            *held = Held::Unknown;
         }
      }
      if let Some((reg, held)) = set
         && let Some(slot) = self.regs.get_mut(usize::from(reg))
      {
         *slot = held;
      }
      clobbered
   }

   /// The renderer field `op` compares with 0 as 4 bytes, and the field in
   /// the view argument then.
   fn zero_test(&self, op: Op) -> Option<(isize, Option<isize>)> {
      let Op::CmpMem {
         base,
         offset,
         size: 4,
         value: 0,
      } = op
      else {
         return None;
      };
      let Held::Field(at) = self.of(base) else {
         return None;
      };
      let view = match self.of(RDX) {
         Held::Word(view) => Some(view),
         _ => None,
      };
      Some((at + offset, view))
   }

   /// Moves to the next step, which the `joined` paths jump to and the step
   /// before falls into unless it `ended`.
   fn enter(&mut self, joined: Option<Self>, ended: bool) {
      match joined {
         Some(joined) if ended => *self = joined,
         Some(joined) => self.meet(&joined),
         None if ended => self.passed.clear(),
         None => {},
      }
   }

   /// Keeps what `other` agrees with, as paths to one step meet.
   fn meet(&mut self, other: &Self) {
      for (mine, theirs) in self.regs.iter_mut().zip(&other.regs) {
         if mine != theirs {
            *mine = Held::Unknown;
         }
      }
      self.passed.retain(|test| other.passed.contains(test));
   }
}

fn join(incoming: &mut HashMap<usize, Path>, target: usize, path: &Path) {
   incoming
      .entry(target)
      .and_modify(|joined| joined.meet(path))
      .or_insert_with(|| path.clone());
}

#[cfg(test)]
mod tests {
   use super::*;

   const RSI: Reg = 6;
   const RAX: Reg = 0;
   const RBX: Reg = 3;
   const R8: Reg = 8;

   const fn step(op: Op, writes: u32) -> Step {
      Step {
         at: 0,
         len: 1,
         op,
         writeback: None,
         writes,
         native: Native::X86(iced_x86::Mnemonic::Nop),
      }
   }

   const fn load(reg: Reg, base: Reg, offset: isize) -> Step {
      step(
         Op::Load {
            reg,
            base,
            offset,
            size: 8,
         },
         1 << reg,
      )
   }

   const fn call() -> Step {
      Step {
         native: Native::X86(iced_x86::Mnemonic::Call),
         ..step(Op::Other, 1 << RAX)
      }
   }

   const fn compare(offset: isize) -> Step {
      step(
         Op::CmpMem {
            base: RSI,
            offset,
            size: 4,
            value: 0,
         },
         0,
      )
   }

   /// `draw`'s clears as Discord builds them: the renderer kept in rsi, the
   /// view argument and the `ClearView` context loaded, the context field's
   /// address in rbx, then the damage test branching to the full clear past
   /// `partial`, the partial clear and a panic.
   fn draw_steps(partial: &[Step]) -> Vec<Step> {
      let mut steps = vec![
         step(Op::Move { dst: RSI, src: RCX }, 1 << RSI),
         load(RDX, RSI, 0xA28),
         load(R8, RSI, 0x9F8),
         step(
            Op::Offset {
               reg:    RBX,
               base:   RSI,
               offset: 0x9F0,
            },
            1 << RBX,
         ),
         compare(0x960),
         step(Op::Branch(address(partial.len(), FULL_CLEAR)), 0),
      ];
      steps.extend_from_slice(partial);
      steps.extend([
         load(RAX, R8, 0),
         load(RAX, RAX, CLEAR_VIEW_SLOT),
         call(),
         step(Op::Jump(address(partial.len(), DONE)), 0),
         step(Op::Move { dst: RBX, src: RAX }, 1 << RBX),
         call(),
         Step {
            native: Native::X86(iced_x86::Mnemonic::Ud2),
            ..step(Op::Other, 0)
         },
         load(RCX, RBX, 0),
         load(RAX, RCX, 0),
         load(RAX, RAX, CLEAR_TARGET_SLOT),
         call(),
      ]);
      for (index, step) in steps.iter_mut().enumerate() {
         step.at = 0x1000 + index * 4;
      }
      steps
   }

   /// Where the full clear starts and where both clears meet, as steps of
   /// [`draw_steps`] without `partial`.
   const FULL_CLEAR: usize = 13;
   const DONE: usize = 16;

   /// The address of step `index` once `partial` steps are in.
   const fn address(partial: usize, index: usize) -> usize {
      0x1000 + (index + partial) * 4
   }

   const CLEARS: DirectxClear = DirectxClear {
      damage:  0x960,
      target:  0xA28,
      context: 0x9F0,
   };

   #[test]
   fn reads_the_damage_tag_view_and_context_draw_clears_with() {
      assert_eq!(directx_clear(&draw_steps(&[])), Ok(CLEARS));
   }

   #[test]
   fn a_path_falling_into_the_clear_hides_its_context() {
      let mut steps = draw_steps(&[]);
      steps[12].native = Native::X86(iced_x86::Mnemonic::Nop);
      assert!(directx_clear(&steps).is_err());
   }

   #[test]
   fn a_test_feeding_no_branch_is_not_the_damage_tag() {
      assert_eq!(directx_clear(&draw_steps(&[compare(0x964)])), Ok(CLEARS));
   }

   #[test]
   fn two_tests_jumping_past_the_partial_clear_are_ambiguous() {
      let branch = step(Op::Branch(address(2, FULL_CLEAR)), 0);
      assert!(directx_clear(&draw_steps(&[compare(0x964), branch])).is_err());
   }

   #[test]
   fn a_clear_view_slot_never_called_is_no_partial_clear() {
      let mut steps = draw_steps(&[]);
      steps[8].native = Native::X86(iced_x86::Mnemonic::Nop);
      assert!(directx_clear(&steps).is_err());
   }

   #[test]
   fn a_branch_past_the_partial_clear_must_reach_the_full_one() {
      // The test jumps past the partial clear to a return, and only the
      // partial clear goes on to the full one further down.
      let mut steps = vec![
         step(Op::Move { dst: RSI, src: RCX }, 1 << RSI),
         load(RDX, RSI, 0xA28),
         load(R8, RSI, 0x9F8),
         step(
            Op::Offset {
               reg:    RBX,
               base:   RSI,
               offset: 0x9F0,
            },
            1 << RBX,
         ),
         compare(0x960),
         step(Op::Branch(0x1000 + 10 * 4), 0),
         load(RAX, R8, 0),
         load(RAX, RAX, CLEAR_VIEW_SLOT),
         call(),
         step(Op::Jump(0x1000 + 11 * 4), 0),
         step(Op::Ret, 0),
         load(RCX, RBX, 0),
         load(RAX, RCX, 0),
         load(RAX, RAX, CLEAR_TARGET_SLOT),
         call(),
      ];
      for (index, step) in steps.iter_mut().enumerate() {
         step.at = 0x1000 + index * 4;
      }
      assert!(directx_clear(&steps).is_err());
   }

   #[test]
   fn the_partial_clear_may_fall_back_to_the_full_one() {
      // As Discord's does when the renderer has no `ID3D11DeviceContext1`.
      let fallback = step(Op::Branch(address(1, FULL_CLEAR)), 0);
      assert_eq!(directx_clear(&draw_steps(&[fallback])), Ok(CLEARS));
   }
}

/// [`locate_clear`] for the running Discord, saved by Sunbird per build,
/// so only the first start on a build locates over the index it lends.
pub fn found() -> Found<DirectxClear> {
   crate::cached("directx_clear", || {
      use phoenix_hook::image::Image;

      // SAFETY: Discord's executable stays mapped for the life of the process.
      let images = unsafe { Image::loaded() };
      let exe = crate::d3d11::module_file(None).ok_or("Discord's executable has no path")?;
      let image = images
         .into_iter()
         .find(|image| std::path::Path::new(&image.path) == exe)
         .ok_or("Discord's executable isn't among the loaded images")?;
      let parts = crate::index_parts().ok_or("Sunbird couldn't index Discord's code")?;
      // SAFETY: Sunbird lent `parts` from its index of this image, and keeps
      // them for the life of the process.
      let index = unsafe { Index::from_parts(&image, Isa::HOST, parts) }?;
      locate_clear(&index)
   })
}

/// The locator on a Discord executable from disk, as Sunbird's `sigscan
/// check` runs its own on each new build:
/// `DISCORD_EXE=<path> cargo test --release -- --ignored`.
#[cfg(test)]
mod check {
   use super::*;

   #[test]
   #[ignore = "needs a Discord executable in DISCORD_EXE"]
   fn locates_on_discord() {
      let path = std::env::var("DISCORD_EXE").expect("DISCORD_EXE names a Discord executable");
      let data = std::fs::read(&path).expect("reading DISCORD_EXE");
      let file = phoenix_sigs::file::BinaryFile::parse(&path, &data).expect("parsing DISCORD_EXE");
      let index = Index::new(file.image(), Isa::HOST);
      let found = locate_clear(&index).expect("directx_clear");
      eprintln!("{found:x?}");
   }
}
