//! What happens in Discord, for background shaders to react to. The gateway
//! events Phoenix receives become a few times and states that the `sunbird`
//! uniform block hands to the theme.

use std::{
   sync::{
      Mutex,
      MutexGuard,
      OnceLock,
      PoisonError,
      atomic::{
         AtomicBool,
         AtomicU16,
         AtomicU64,
         Ordering,
      },
   },
   time::{
      Duration,
      Instant,
   },
};

use serde::Deserialize;
use serde_json::Value;

/// What a shader reads for something that hasn't happened, about 11 days.
pub const NEVER: f32 = 1.0e6;

/// The Discord part of the `sunbird` uniform block, in the prelude's order.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Signals {
   pub message:       f32,
   pub mention:       f32,
   pub dm:            f32,
   pub sent:          f32,
   pub typing:        f32,
   pub typed:         f32,
   pub began_typing:  f32,
   pub voice_changed: f32,
   pub in_voice:      f32,
   pub messages:      f32,
}

impl Default for Signals {
   fn default() -> Self {
      Self {
         message:       NEVER,
         mention:       NEVER,
         dm:            NEVER,
         sent:          NEVER,
         typing:        NEVER,
         typed:         NEVER,
         began_typing:  NEVER,
         voice_changed: NEVER,
         in_voice:      0.0,
         messages:      0.0,
      }
   }
}

/// The moments a shader gets the age of.
#[derive(Clone, Copy)]
enum Stamp {
   Message,
   Mention,
   Dm,
   Sent,
   Typing,
   /// You started typing, on this device or another.
   Typed,
   /// The first of a run of your typing notices.
   Began,
   Voice,
}

/// Microseconds after [`EPOCH`] plus one, so zero means never.
static STAMPS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static EPOCH: OnceLock<Instant> = OnceLock::new();
/// Whether a theme shader draws, so busy accounts don't parse every message
/// for nothing.
static LISTENING: AtomicBool = AtomicBool::new(false);
static IN_VOICE: AtomicBool = AtomicBool::new(false);
/// Discord shows someone typing for ten seconds after each notice. Yours
/// less than this apart are one run, which `began_typing` counts from.
const RUN_GAP: Duration = Duration::from_secs(15);
/// Messages from others seen while listening, wrapping, for shaders that
/// place each one somewhere new.
static MESSAGES: AtomicU16 = AtomicU16::new(0);
/// The accounts signed in here: each `READY`'s user with its gateway session,
/// and the user Sunbird reads from Discord's database, which the plugin hands
/// over when it loads, often long after `READY`. Until one is known, your own
/// messages and typing count as others' and mentions of you aren't told
/// apart.
static ACCOUNTS: Mutex<Vec<Account>> = Mutex::new(Vec::new());

struct Account {
   id:      u64,
   session: Option<String>,
}

#[derive(Deserialize)]
struct Ready {
   session_id: Option<String>,
   user:       Option<User>,
}

#[derive(Deserialize)]
struct User {
   id: Value,
}

#[derive(Deserialize)]
struct Message {
   author:           Option<User>,
   guild_id:         Option<Value>,
   #[serde(default)]
   mentions:         Vec<User>,
   #[serde(default)]
   mention_everyone: bool,
}

#[derive(Deserialize)]
struct Typing {
   user_id: Value,
}

#[derive(Deserialize)]
struct VoiceState {
   #[serde(rename = "user_id")]
   user:    Value,
   #[serde(rename = "channel_id")]
   channel: Option<Value>,
   #[serde(rename = "session_id")]
   session: Option<String>,
}

/// Turns on parsing of message and typing events while a shader draws.
pub fn listen(on: bool) {
   LISTENING.store(on, Ordering::Release);
}

/// Notes gateway event `name`, or `current-user` with the signed-in user's
/// id. `data` reads its JSON, only asked for the events this uses.
pub fn record<'a>(name: &str, data: &dyn Fn() -> Option<&'a str>) {
   let read: fn(&str) = match name {
      "READY" => ready,
      "current-user" => current_user,
      "VOICE_STATE_UPDATE" => voice,
      "MESSAGE_CREATE" if LISTENING.load(Ordering::Acquire) => message,
      "TYPING_START" if LISTENING.load(Ordering::Acquire) => typing,
      _ => return,
   };
   if let Some(data) = data() {
      read(data);
   }
}

/// What the shader reads this frame.
pub fn signals() -> Signals {
   let since = |stamp: Stamp| {
      match STAMPS[stamp as usize].load(Ordering::Acquire) {
         0 => NEVER,
         at => {
            elapsed()
               .saturating_sub(Duration::from_micros(at - 1))
               .as_secs_f32()
               .min(NEVER)
         },
      }
   };
   Signals {
      message:       since(Stamp::Message),
      mention:       since(Stamp::Mention),
      dm:            since(Stamp::Dm),
      sent:          since(Stamp::Sent),
      typing:        since(Stamp::Typing),
      typed:         since(Stamp::Typed),
      began_typing:  since(Stamp::Began),
      voice_changed: since(Stamp::Voice),
      in_voice:      f32::from(u8::from(IN_VOICE.load(Ordering::Acquire))),
      messages:      f32::from(MESSAGES.load(Ordering::Acquire)),
   }
}

fn elapsed() -> Duration {
   EPOCH.get_or_init(Instant::now).elapsed()
}

fn stamp(stamp: Stamp) {
   let at = u64::try_from(elapsed().as_micros()).unwrap_or(u64::MAX - 1);
   STAMPS[stamp as usize].store(at + 1, Ordering::Release);
}

/// Discord ids come as strings, numbers are taken too.
fn snowflake(value: &Value) -> Option<u64> {
   match value {
      Value::String(text) => text.parse().ok(),
      other => other.as_u64(),
   }
}

fn ready(data: &str) {
   let Ok(ready) = serde_json::from_str::<Ready>(data) else {
      return;
   };
   if let Some(id) = ready.user.as_ref().and_then(|user| snowflake(&user.id)) {
      let mut accounts = accounts();
      accounts.retain(|account| account.id != id);
      accounts.push(Account {
         id,
         session: ready.session_id,
      });
   }
   // A new connection starts outside any voice channel.
   IN_VOICE.store(false, Ordering::Release);
}

fn current_user(data: &str) {
   let Ok(id) = data.trim().parse() else {
      return;
   };
   let mut accounts = accounts();
   if !accounts.iter().any(|account| account.id == id) {
      accounts.push(Account { id, session: None });
   }
}

fn accounts() -> MutexGuard<'static, Vec<Account>> {
   ACCOUNTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `id` is one of the accounts signed in here.
fn mine(id: Option<u64>) -> bool {
   id.is_some_and(|id| accounts().iter().any(|account| account.id == id))
}

fn message(data: &str) {
   let Ok(message) = serde_json::from_str::<Message>(data) else {
      return;
   };
   if mine(message.author.as_ref().and_then(|user| snowflake(&user.id))) {
      stamp(Stamp::Sent);
      return;
   }
   stamp(Stamp::Message);
   MESSAGES.fetch_add(1, Ordering::AcqRel);
   if message.guild_id.is_none() {
      stamp(Stamp::Dm);
   }
   let named = message
      .mentions
      .iter()
      .any(|user| mine(snowflake(&user.id)));
   if named || message.mention_everyone {
      stamp(Stamp::Mention);
   }
}

fn typing(data: &str) {
   let Ok(typing) = serde_json::from_str::<Typing>(data) else {
      return;
   };
   if mine(snowflake(&typing.user_id)) {
      typed();
   } else {
      stamp(Stamp::Typing);
   }
}

fn typed() {
   let last = STAMPS[Stamp::Typed as usize].load(Ordering::Acquire);
   if last == 0 || elapsed().saturating_sub(Duration::from_micros(last - 1)) >= RUN_GAP {
      stamp(Stamp::Began);
   }
   stamp(Stamp::Typed);
}

fn voice(data: &str) {
   let Ok(state) = serde_json::from_str::<VoiceState>(data) else {
      return;
   };
   let Some(user) = snowflake(&state.user) else {
      return;
   };
   let session = {
      let accounts = accounts();
      let Some(account) = accounts.iter().find(|account| account.id == user) else {
         return;
      };
      account.session.clone()
   };
   // The same account in a call on another device isn't this window's call.
   if let (Some(ours), Some(theirs)) = (session, &state.session)
      && ours != *theirs
   {
      return;
   }
   let joined = state.channel.is_some();
   if IN_VOICE.swap(joined, Ordering::AcqRel) != joined {
      stamp(Stamp::Voice);
   }
}

#[cfg(test)]
mod tests {
   use super::*;

   fn feed(name: &str, data: &str) {
      record(name, &|| Some(data));
   }

   /// The state is global, so one test walks through every event in order.
   #[test]
   fn turns_gateway_events_into_signals() {
      feed(
         "READY",
         r#"{"v":10,"session_id":"abc","user":{"id":"42","username":"me"},"guilds":[]}"#,
      );
      feed("MESSAGE_CREATE", r#"{"author":{"id":"7"},"content":"hi"}"#);
      assert_eq!(
         signals().message,
         NEVER,
         "nothing is parsed before a shader listens"
      );

      listen(true);
      feed(
         "MESSAGE_CREATE",
         r#"{"author":{"id":"7"},"guild_id":"1","mentions":[],"content":"hi"}"#,
      );
      let after_guild = signals();
      assert!(after_guild.message < 1.0);
      assert_eq!(after_guild.dm, NEVER);
      assert_eq!(after_guild.mention, NEVER);
      assert_eq!(after_guild.messages, 1.0);

      feed(
         "MESSAGE_CREATE",
         r#"{"author":{"id":"7"},"mentions":[{"id":"42"}]}"#,
      );
      let after_dm = signals();
      assert!(after_dm.dm < 1.0 && after_dm.mention < 1.0);
      assert_eq!(after_dm.sent, NEVER);

      feed("MESSAGE_CREATE", r#"{"author":{"id":"42"},"guild_id":"1"}"#);
      let after_own = signals();
      assert!(after_own.sent < 1.0);
      assert_eq!(after_own.messages, 2.0, "your own messages aren't counted");

      feed("TYPING_START", r#"{"user_id":"42","channel_id":"5"}"#);
      let after_typed = signals();
      assert_eq!(after_typed.typing, NEVER);
      assert!(after_typed.typed < 1.0 && after_typed.began_typing < 1.0);
      std::thread::sleep(Duration::from_millis(20));
      feed("TYPING_START", r#"{"user_id":"42","channel_id":"5"}"#);
      let again = signals();
      assert!(again.began_typing > again.typed, "one run of typing");
      feed("TYPING_START", r#"{"user_id":"7","channel_id":"5"}"#);
      assert!(signals().typing < 1.0);

      feed(
         "VOICE_STATE_UPDATE",
         r#"{"user_id":"42","channel_id":"9","session_id":"phone"}"#,
      );
      assert_eq!(signals().in_voice, 0.0, "another device's call");
      feed(
         "VOICE_STATE_UPDATE",
         r#"{"user_id":"42","channel_id":"9","session_id":"abc"}"#,
      );
      let joined = signals();
      assert_eq!(joined.in_voice, 1.0);
      assert!(joined.voice_changed < 1.0);
      feed(
         "VOICE_STATE_UPDATE",
         r#"{"user_id":"42","channel_id":null,"session_id":"abc"}"#,
      );
      assert_eq!(signals().in_voice, 0.0);

      // A second account's READY, then the user Sunbird read from Discord's
      // database: mentions of either are yours, and 42 still is.
      feed(
         "READY",
         r#"{"session_id":"def","user":{"id":"44","username":"alt"}}"#,
      );
      feed("current-user", "43");
      for (mentioned, why) in [
         ("43", "the current user"),
         ("44", "another account"),
         ("42", "the first account"),
      ] {
         std::thread::sleep(Duration::from_millis(20));
         let before = signals().mention;
         feed(
            "MESSAGE_CREATE",
            &format!(
               r#"{{"author":{{"id":"7"}},"guild_id":"1","mentions":[{{"id":"{mentioned}"}}]}}"#
            ),
         );
         assert!(signals().mention < before, "{why}");
      }

      feed("MESSAGE_CREATE", "not json");
      record("PRESENCE_UPDATE", &|| {
         unreachable!("only the events used are read")
      });
      listen(false);
   }
}
