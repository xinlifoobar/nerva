//! Conversations: a [`Session`] holds one conversation's history and runs
//! each new user turn; [`Sessions`] holds many, keyed by [`SessionId`].
//!
//! A turn is the agent loop of `docs/tool-use.md`: ask the model; if it
//! calls tools, run them (asking the front end first where a tool needs
//! approval), add the results, and ask again, until it answers in text.
//!
//! There is no global state. A front end owns a [`Sessions`] value and
//! passes it where it is needed, so several independent conversations (or
//! several front ends in one process) never share anything by accident.
//! Sessions live in memory only for now.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::watch;

use crate::provider::{
    GenerateRequest, Message, ProviderError, Role, SamplingParams, ServerProvider, StopReason,
    ToolCall, Usage,
};
use crate::tool::{ToolContext, ToolOutput, Toolbox};

/// Tool results longer than this are cut before they enter the history, to
/// protect the context window.
const MAX_RESULT_BYTES: usize = 16 * 1024;

/// How long a cancelled tool gets to stop by itself (a command gets
/// `SIGTERM` and a grace period) before it is dropped, which kills what it
/// started.
const CANCEL_GRACE: Duration = Duration::from_secs(2);

/// Identifies a [`Session`] within a [`Sessions`] store.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SessionId(String);

impl SessionId {
    /// A fresh random id: 16 hex characters.
    ///
    /// Each `RandomState` gets its own random keys, so two ids made in the
    /// same nanosecond still differ. The time is mixed in only so the input
    /// is not empty. No dependency or global counter is needed.
    fn random() -> Self {
        let mut h = RandomState::new().build_hasher();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        h.write_u128(nanos);
        SessionId(format!("{:016x}", h.finish()))
    }

    /// The id as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// How a [`Session`] asks the model for each reply.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionConfig {
    /// Sent as the first message of every request, if set.
    pub system: Option<String>,
    /// The most tokens one reply may have.
    pub max_tokens: u32,
    /// Sampling for every reply.
    pub sampling: SamplingParams,
    /// The most model calls one turn may make, so a model that keeps
    /// calling tools cannot loop forever.
    pub max_steps: u32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig {
            system: None,
            max_tokens: 1024,
            sampling: SamplingParams::default(),
            max_steps: 16,
        }
    }
}

/// Something that happened during a turn, in order, for the front end to
/// show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A piece of the model's text, as it is generated.
    Text(String),
    /// The model called a tool. Sent before approval is asked and the tool
    /// runs.
    ToolCall(ToolCall),
    /// A call's result, as the model will read it.
    ToolResult {
        /// The call's id.
        id: String,
        /// What it returned.
        output: ToolOutput,
    },
}

/// The front end's answer to "may this call run?".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Approval {
    /// Run this one call. Never remembered.
    Allow,
    /// Do not run it; the model is told it was declined.
    Deny,
    /// Run it, and every later call of the same tool in this session,
    /// without asking again.
    AllowForSession,
}

/// Why a turn ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnEndReason {
    /// The model answered without calling a tool, for this reason.
    Done(StopReason),
    /// [`SessionConfig::max_steps`] model calls were made.
    StepLimit,
    /// The front end cancelled the turn.
    Cancelled,
}

/// How one user turn ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnEnd {
    /// Why.
    pub reason: TurnEndReason,
    /// The text of the turn's last model reply.
    pub text: String,
    /// Tokens of every model call in the turn, added up.
    pub usage: Usage,
}

/// One conversation with a model.
#[derive(Debug, Clone)]
pub struct Session {
    id: SessionId,
    provider: ServerProvider,
    config: SessionConfig,
    /// Tools the model may call; `None` for plain chat.
    toolbox: Option<Toolbox>,
    /// Tools the user allowed for the rest of the session. Only an
    /// [`Approval::AllowForSession`] answer adds to it.
    allowed: HashSet<String>,
    /// The conversation: user turns, the model's replies, and tool results.
    /// The system prompt is not kept here: it comes from `config` on every
    /// request.
    history: Vec<Message>,
}

impl Session {
    fn new(
        id: SessionId,
        provider: ServerProvider,
        config: SessionConfig,
        toolbox: Option<Toolbox>,
    ) -> Self {
        Session {
            id,
            provider,
            config,
            toolbox,
            allowed: HashSet::new(),
            history: Vec::new(),
        }
    }

    /// This session's id.
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// The conversation so far, oldest first, without the system prompt.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// How replies are requested.
    pub fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// The tools this session's model may call, if any.
    pub fn toolbox(&self) -> Option<&Toolbox> {
        self.toolbox.as_ref()
    }

    /// Sends `text` as the next user turn and returns how it ended, with no
    /// events shown, every approval declined, and no way to cancel.
    pub async fn send(&mut self, text: &str) -> Result<TurnEnd, ProviderError> {
        self.send_turn(text, |_| {}, |_| Approval::Deny, std::future::pending())
            .await
    }

    /// Runs one user turn: `text`, then model calls and tool calls until
    /// the model answers in text, [`SessionConfig::max_steps`] is reached,
    /// or `cancel` resolves.
    ///
    /// `on_event` sees the turn as it happens. `approve` is asked before
    /// each call of a tool that needs approval, unless the user allowed
    /// that tool for the session.
    ///
    /// Steps that completed stay in the history even if the turn then
    /// fails or is cancelled, since their tools may have changed things the
    /// model should know about. A turn that fails or is cancelled before
    /// its first step completes leaves the history as it was.
    pub async fn send_turn(
        &mut self,
        text: &str,
        mut on_event: impl FnMut(Event),
        mut approve: impl FnMut(&ToolCall) -> Approval,
        cancel: impl Future<Output = ()>,
    ) -> Result<TurnEnd, ProviderError> {
        tokio::pin!(cancel);
        let before = self.history.len();
        self.history.push(Message::text(Role::User, text));
        let mut usage = Usage {
            input_tokens: 0,
            output_tokens: 0,
        };
        let end = |reason, text, usage| {
            Ok(TurnEnd {
                reason,
                text,
                usage,
            })
        };
        // The last reply's text, kept across steps: a turn that ends before
        // its next reply ends with the one it has.
        let mut text = String::new();
        for step in 0..self.config.max_steps {
            let request = self.request();
            let reply = tokio::select! {
                reply = self.provider.generate_stream(&request, |t| on_event(Event::Text(t.to_owned()))) => reply,
                () = &mut cancel => {
                    if step == 0 {
                        self.history.truncate(before);
                    }
                    return end(TurnEndReason::Cancelled, text, usage);
                }
            };
            let reply = match reply {
                Ok(reply) => reply,
                Err(e) => {
                    if step == 0 {
                        self.history.truncate(before);
                    }
                    return Err(e);
                }
            };
            usage.input_tokens += reply.usage.input_tokens;
            usage.output_tokens += reply.usage.output_tokens;
            let calls = reply.message.tool_calls.clone();
            text = reply.message.content.clone();
            self.history.push(reply.message);
            if calls.is_empty() {
                return end(TurnEndReason::Done(reply.stop_reason), text, usage);
            }
            let mut cancelled = false;
            for call in calls {
                on_event(Event::ToolCall(call.clone()));
                let output = if cancelled {
                    ToolOutput::error("Not run: the user cancelled the turn.")
                } else {
                    let (output, was_cancelled) =
                        self.call_tool(&call, &mut approve, &mut cancel).await;
                    cancelled = was_cancelled;
                    output
                };
                let output = truncated(output);
                on_event(Event::ToolResult {
                    id: call.id.clone(),
                    output: output.clone(),
                });
                let mut result = Message::text(Role::Tool, output.content);
                result.tool_call_id = Some(call.id);
                self.history.push(result);
            }
            if cancelled {
                return end(TurnEndReason::Cancelled, text, usage);
            }
        }
        end(TurnEndReason::StepLimit, text, usage)
    }

    /// Runs one call, after approval if it needs it. Returns its output and
    /// whether the user cancelled the turn while it ran.
    async fn call_tool(
        &mut self,
        call: &ToolCall,
        approve: &mut impl FnMut(&ToolCall) -> Approval,
        cancel: &mut std::pin::Pin<&mut impl Future<Output = ()>>,
    ) -> (ToolOutput, bool) {
        let Some(toolbox) = &self.toolbox else {
            return (ToolOutput::error("No tools are available."), false);
        };
        let Some(tool) = toolbox.get(&call.name) else {
            return (
                ToolOutput::error(format!("There is no tool named `{}`.", call.name)),
                false,
            );
        };
        let args = match serde_json::from_str(&call.arguments) {
            Ok(serde_json::Value::Object(args)) => serde_json::Value::Object(args),
            _ => {
                return (
                    ToolOutput::error("The arguments must be a JSON object."),
                    false,
                );
            }
        };
        if tool.needs_approval() && !self.allowed.contains(&call.name) {
            match approve(call) {
                Approval::Allow => {}
                Approval::AllowForSession => {
                    self.allowed.insert(call.name.clone());
                }
                Approval::Deny => {
                    return (ToolOutput::error("The user declined this call."), false);
                }
            }
        }
        let (tx, rx) = watch::channel(false);
        let cx = ToolContext {
            sandbox: toolbox.sandbox().clone(),
            cancel: rx,
        };
        let run = tool.call(args, &cx);
        tokio::pin!(run);
        tokio::select! {
            output = &mut run => (output, false),
            () = cancel.as_mut() => {
                // Let the tool stop by itself, then drop it.
                let _ = tx.send(true);
                let stopped = tokio::time::timeout(CANCEL_GRACE, run).await;
                let mut content = "The user cancelled this call.".to_owned();
                if let Ok(output) = stopped
                    && !output.content.is_empty()
                {
                    content.push_str(" Output so far:\n");
                    content.push_str(&output.content);
                }
                (ToolOutput::error(content), true)
            }
        }
    }

    /// Forgets every turn. The config, and the tools allowed for the
    /// session, stay.
    pub fn clear(&mut self) {
        self.history.clear();
    }

    /// The request for the next model call: system prompt, then history,
    /// with the session's tools.
    fn request(&self) -> GenerateRequest {
        let system = self
            .config
            .system
            .as_ref()
            .map(|s| Message::text(Role::System, s.clone()));
        GenerateRequest {
            messages: system
                .into_iter()
                .chain(self.history.iter().cloned())
                .collect(),
            tools: self
                .toolbox
                .as_ref()
                .map(Toolbox::specs)
                .unwrap_or_default(),
            max_tokens: self.config.max_tokens,
            sampling: self.config.sampling,
            stop: Vec::new(),
        }
    }
}

/// `output` cut to [`MAX_RESULT_BYTES`], at a character boundary, with a
/// note saying so.
fn truncated(mut output: ToolOutput) -> ToolOutput {
    if output.content.len() > MAX_RESULT_BYTES {
        let mut end = MAX_RESULT_BYTES;
        while !output.content.is_char_boundary(end) {
            end -= 1;
        }
        let total = output.content.len();
        output.content.truncate(end);
        output
            .content
            .push_str(&format!("\n[output cut at {end} of {total} bytes]"));
    }
    output
}

/// The sessions a front end holds, keyed by [`SessionId`].
#[derive(Debug, Default)]
pub struct Sessions {
    by_id: HashMap<SessionId, Session>,
    /// Ids in creation order, so listings are stable.
    order: Vec<SessionId>,
}

impl Sessions {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a new, empty session and returns its id. With a `toolbox`,
    /// its model may call those tools; with `None` it only chats.
    pub fn create(
        &mut self,
        provider: ServerProvider,
        config: SessionConfig,
        toolbox: Option<Toolbox>,
    ) -> SessionId {
        let id = loop {
            let id = SessionId::random();
            if !self.by_id.contains_key(&id) {
                break id;
            }
        };
        self.by_id.insert(
            id.clone(),
            Session::new(id.clone(), provider, config, toolbox),
        );
        self.order.push(id.clone());
        id
    }

    /// The session with `id`.
    pub fn get(&self, id: &SessionId) -> Option<&Session> {
        self.by_id.get(id)
    }

    /// The session with `id`, to send to.
    pub fn get_mut(&mut self, id: &SessionId) -> Option<&mut Session> {
        self.by_id.get_mut(id)
    }

    /// Looks up a session by the text of its id.
    pub fn find(&self, id: &str) -> Option<&SessionId> {
        self.order.iter().find(|s| s.as_str() == id)
    }

    /// Removes and returns the session with `id`.
    pub fn remove(&mut self, id: &SessionId) -> Option<Session> {
        self.order.retain(|s| s != id);
        self.by_id.remove(id)
    }

    /// Every session's id, oldest first.
    pub fn ids(&self) -> &[SessionId] {
        &self.order
    }

    /// How many sessions there are.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider() -> ServerProvider {
        ServerProvider::new("http://127.0.0.1:1", "m")
    }

    fn msg(role: Role, content: &str) -> Message {
        Message::text(role, content)
    }

    #[test]
    fn request_puts_system_first_then_history_then_user() {
        let config = SessionConfig {
            system: Some("Be brief.".into()),
            max_tokens: 7,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
            },
            ..SessionConfig::default()
        };
        let mut s = Session::new(SessionId::random(), provider(), config.clone(), None);
        s.history = vec![
            msg(Role::User, "a"),
            msg(Role::Assistant, "b"),
            msg(Role::User, "c"),
        ];
        let req = s.request();
        assert_eq!(
            req.messages,
            vec![
                msg(Role::System, "Be brief."),
                msg(Role::User, "a"),
                msg(Role::Assistant, "b"),
                msg(Role::User, "c"),
            ]
        );
        assert_eq!(req.max_tokens, 7);
        assert_eq!(req.sampling, config.sampling);
        assert!(req.stop.is_empty());
    }

    #[test]
    fn request_without_system_prompt() {
        let mut s = Session::new(
            SessionId::random(),
            provider(),
            SessionConfig::default(),
            None,
        );
        s.history.push(msg(Role::User, "hi"));
        let req = s.request();
        assert_eq!(req.messages, vec![msg(Role::User, "hi")]);
        assert!(req.tools.is_empty());
    }

    #[test]
    fn clear_keeps_config() {
        let config = SessionConfig {
            system: Some("x".into()),
            ..SessionConfig::default()
        };
        let mut s = Session::new(SessionId::random(), provider(), config.clone(), None);
        s.history.push(msg(Role::User, "a"));
        s.clear();
        assert!(s.history().is_empty());
        assert_eq!(s.config(), &config);
    }

    #[test]
    fn store_keeps_sessions_by_id_in_order() {
        let mut store = Sessions::new();
        assert!(store.is_empty());
        let a = store.create(provider(), SessionConfig::default(), None);
        let b = store.create(provider(), SessionConfig::default(), None);
        assert_ne!(a, b);
        assert_eq!(a.as_str().len(), 16);
        assert_eq!(store.ids(), [a.clone(), b.clone()]);
        assert_eq!(store.get(&a).unwrap().id(), &a);
        assert_eq!(store.find(b.as_str()), Some(&b));
        assert_eq!(store.find("nope"), None);

        store
            .get_mut(&a)
            .unwrap()
            .history
            .push(msg(Role::User, "x"));
        assert!(store.get(&b).unwrap().history().is_empty());

        assert!(store.remove(&a).is_some());
        assert!(store.get(&a).is_none());
        assert_eq!(store.ids(), [b]);
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn long_results_are_cut_at_a_char_boundary() {
        let short = ToolOutput::ok("fine");
        assert_eq!(truncated(short.clone()), short);
        let long = ToolOutput::error("é".repeat(MAX_RESULT_BYTES));
        let cut = truncated(long);
        assert!(cut.is_error);
        let (kept, note) = cut.content.split_once("\n[").unwrap();
        assert_eq!(kept, "é".repeat(MAX_RESULT_BYTES / 2));
        assert_eq!(
            note,
            format!(
                "output cut at {MAX_RESULT_BYTES} of {} bytes]",
                2 * MAX_RESULT_BYTES
            )
        );
    }

    #[test]
    fn ids_differ() {
        let ids: std::collections::HashSet<_> = (0..1000).map(|_| SessionId::random()).collect();
        assert_eq!(ids.len(), 1000);
    }
}
