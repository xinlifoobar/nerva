//! Server-sent events: runs a prepared generation on a blocking thread and
//! streams it to the client, for every API that streams.

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::sync::Arc;

use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use tokio::sync::mpsc;

use crate::AppState;
use crate::error::GenerateError;
use crate::generate::Prepared;
use inference::chat::StreamEvent;

/// Events buffered between the generating thread and the client. Small: a
/// slow client should slow generation down rather than pile up text.
const BUFFER: usize = 16;

/// One server-sent event before it is written out: its name and its data,
/// already serialized to JSON text. Kept as a value so the API adapters can
/// be tested on it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SseEvent {
    /// The `event:` field. `None` sends none: Chat Completions streams
    /// carry only `data:` lines.
    pub name: Option<&'static str>,
    /// The `data:` field: one line, JSON except for Chat Completions'
    /// closing `[DONE]`.
    pub data: String,
}

impl SseEvent {
    /// An event named `name` whose data is `data` serialized straight to
    /// JSON text, with no `serde_json::Value` in between.
    pub(crate) fn json(name: &'static str, data: &impl Serialize) -> Self {
        // Every type sent here is a derived struct or enum with string keys
        // and no maps, which always serializes.
        let data = serde_json::to_string(data).expect("event data serializes to JSON");
        SseEvent {
            name: Some(name),
            data,
        }
    }

    /// An unnamed event whose data is `data` serialized to JSON text, as
    /// [`json`](Self::json).
    pub(crate) fn unnamed_json(data: &impl Serialize) -> Self {
        let data = serde_json::to_string(data).expect("event data serializes to JSON");
        SseEvent { name: None, data }
    }

    /// An unnamed event with `data` as it is, not JSON.
    pub(crate) fn unnamed_raw(data: &str) -> Self {
        SseEvent {
            name: None,
            data: data.to_owned(),
        }
    }

    /// The data parsed back, for tests.
    #[cfg(test)]
    pub(crate) fn parsed(&self) -> serde_json::Value {
        serde_json::from_str(&self.data).expect("event data is JSON")
    }
}

/// Streams `prepared` as server-sent events: `first`, then whatever `render`
/// makes of each [`StreamEvent`] and, if the engine fails after the stream
/// started, of the error.
///
/// Generation runs on a blocking thread and sends events through a bounded
/// channel. When the client disconnects, axum drops the response body and
/// with it the receiver; the next send fails and generation is cancelled.
pub(crate) fn respond<R>(
    state: Arc<AppState>,
    prepared: Prepared,
    first: Vec<SseEvent>,
    mut render: R,
) -> Response
where
    R: FnMut(Result<StreamEvent, GenerateError>) -> Vec<SseEvent> + Send + 'static,
{
    let (tx, rx) = mpsc::channel(BUFFER);
    tokio::task::spawn_blocking(move || {
        if send(&tx, first).is_break() {
            return;
        }
        let result = state
            .generator
            .run(prepared, |event| send(&tx, render(Ok(event))));
        if let Err(e) = result {
            // The stream ends here either way.
            let _ = send(&tx, render(Err(e)));
        }
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|event| (Ok::<_, Infallible>(event), rx))
    });
    Sse::new(stream).into_response()
}

/// Sends `events` in order; breaks once the client is gone.
fn send(tx: &mpsc::Sender<Event>, events: Vec<SseEvent>) -> ControlFlow<()> {
    for SseEvent { name, data } in events {
        let mut event = Event::default().data(data);
        if let Some(name) = name {
            event = event.event(name);
        }
        if tx.blocking_send(event).is_err() {
            return ControlFlow::Break(());
        }
    }
    ControlFlow::Continue(())
}
