//! Conversations: a [`Session`] holds one conversation's history and sends
//! each new user turn to the model; [`Sessions`] holds many, keyed by
//! [`SessionId`].
//!
//! There is no global state. A front end owns a [`Sessions`] value and
//! passes it where it is needed, so several independent conversations (or
//! several front ends in one process) never share anything by accident.
//! Sessions live in memory only for now.

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::provider::{
    GenerateRequest, Message, ProviderError, Role, SamplingParams, ServerProvider, StopReason,
    Usage,
};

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
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig {
            system: None,
            max_tokens: 1024,
            sampling: SamplingParams::default(),
        }
    }
}

/// The model's answer to one user turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    /// The assistant's text.
    pub text: String,
    /// Why generation stopped.
    pub stop_reason: StopReason,
    /// Tokens used by this turn's request.
    pub usage: Usage,
}

/// One conversation with a model.
#[derive(Debug, Clone)]
pub struct Session {
    id: SessionId,
    provider: ServerProvider,
    config: SessionConfig,
    /// User and assistant turns, alternating. The system prompt is not kept
    /// here: it comes from `config` on every request.
    history: Vec<Message>,
}

impl Session {
    fn new(id: SessionId, provider: ServerProvider, config: SessionConfig) -> Self {
        Session {
            id,
            provider,
            config,
            history: Vec::new(),
        }
    }

    /// This session's id.
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// The turns so far, oldest first, without the system prompt.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// How replies are requested.
    pub fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// Sends `text` as the next user turn and returns the model's reply.
    ///
    /// Both turns are added to the history only when the call succeeds. A
    /// failed turn (server down, context full) leaves the history as it
    /// was, so the user can retry or [`clear`](Self::clear) it.
    pub async fn send(&mut self, text: &str) -> Result<Reply, ProviderError> {
        self.send_streaming(text, |_| {}).await
    }

    /// Like [`send`](Self::send), but passes the reply's text to `on_text`
    /// piece by piece as the model generates it.
    ///
    /// If the call fails partway, the pieces already passed are not part of
    /// any reply: the history stays as it was.
    pub async fn send_streaming(
        &mut self,
        text: &str,
        on_text: impl FnMut(&str),
    ) -> Result<Reply, ProviderError> {
        let user = Message {
            role: Role::User,
            content: text.to_owned(),
        };
        let resp = self
            .provider
            .generate_stream(&self.request(&user), on_text)
            .await?;
        let reply = Reply {
            text: resp.message.content.clone(),
            stop_reason: resp.stop_reason,
            usage: resp.usage,
        };
        self.history.push(user);
        self.history.push(resp.message);
        Ok(reply)
    }

    /// Forgets every turn. The config stays.
    pub fn clear(&mut self) {
        self.history.clear();
    }

    /// The request for the next turn: system prompt, history, then `user`.
    fn request(&self, user: &Message) -> GenerateRequest {
        let system = self.config.system.as_ref().map(|s| Message {
            role: Role::System,
            content: s.clone(),
        });
        GenerateRequest {
            messages: system
                .into_iter()
                .chain(self.history.iter().cloned())
                .chain([user.clone()])
                .collect(),
            max_tokens: self.config.max_tokens,
            sampling: self.config.sampling,
            stop: Vec::new(),
        }
    }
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

    /// Starts a new, empty session and returns its id.
    pub fn create(&mut self, provider: ServerProvider, config: SessionConfig) -> SessionId {
        let id = loop {
            let id = SessionId::random();
            if !self.by_id.contains_key(&id) {
                break id;
            }
        };
        self.by_id
            .insert(id.clone(), Session::new(id.clone(), provider, config));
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
        Message {
            role,
            content: content.into(),
        }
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
        };
        let mut s = Session::new(SessionId::random(), provider(), config.clone());
        s.history = vec![msg(Role::User, "a"), msg(Role::Assistant, "b")];
        let req = s.request(&msg(Role::User, "c"));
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
        let s = Session::new(SessionId::random(), provider(), SessionConfig::default());
        let req = s.request(&msg(Role::User, "hi"));
        assert_eq!(req.messages, vec![msg(Role::User, "hi")]);
    }

    #[test]
    fn clear_keeps_config() {
        let config = SessionConfig {
            system: Some("x".into()),
            ..SessionConfig::default()
        };
        let mut s = Session::new(SessionId::random(), provider(), config.clone());
        s.history.push(msg(Role::User, "a"));
        s.clear();
        assert!(s.history().is_empty());
        assert_eq!(s.config(), &config);
    }

    #[test]
    fn store_keeps_sessions_by_id_in_order() {
        let mut store = Sessions::new();
        assert!(store.is_empty());
        let a = store.create(provider(), SessionConfig::default());
        let b = store.create(provider(), SessionConfig::default());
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
    fn ids_differ() {
        let ids: std::collections::HashSet<_> = (0..1000).map(|_| SessionId::random()).collect();
        assert_eq!(ids.len(), 1000);
    }
}
