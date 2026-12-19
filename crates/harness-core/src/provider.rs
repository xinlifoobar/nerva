//! Calling a model: the harness asks `inference-server` over HTTP.
//!
//! The harness never loads a model itself. It sends an IR
//! [`GenerateRequest`] to a running `nerva-server` at its IR endpoint
//! (`POST /nerva/v1/generate`) and gets a [`GenerateResponse`] back. The JSON
//! types come from [`inference_server::ir`], the same ones the server
//! parses with, so the two sides share one wire format. A reply can also be
//! streamed ([`ServerProvider::generate_stream`]): the server then sends it
//! as server-sent events as it is generated.

use std::fmt;

use inference_server::ir::{ErrorBody, ErrorKind, IrRequest, IrResponse, StreamEventJson};

pub use inference_server::ir::{
    GenerateRequest, GenerateResponse, Message, Role, SamplingParams, StopReason, ToolCall,
    ToolSpec, Usage,
};

/// A model served by a `nerva-server`.
#[derive(Debug, Clone)]
pub struct ServerProvider {
    client: reqwest::Client,
    url: String,
    model: String,
}

impl ServerProvider {
    /// A provider for `model` on the server at `base_url`, such as
    /// `http://127.0.0.1:8080`. `model` must be the name the server was
    /// started with.
    pub fn new(base_url: &str, model: impl Into<String>) -> Self {
        ServerProvider {
            client: reqwest::Client::new(),
            url: format!(
                "{}{}",
                base_url.trim_end_matches('/'),
                inference_server::ir::PATH
            ),
            model: model.into(),
        }
    }

    /// The model this provider asks for.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Generates the assistant's reply to `req`.
    pub async fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, ProviderError> {
        let resp = self.post(IrRequest::new(self.model.as_str(), req)).await?;
        let status = resp.status();
        let body = resp.bytes().await.map_err(ProviderError::Http)?;
        let resp: IrResponse =
            serde_json::from_slice(&body).map_err(|error| ProviderError::Malformed {
                status: status.as_u16(),
                error,
            })?;
        Ok(resp.to_ir())
    }

    /// Generates the assistant's reply to `req`, passing each piece of text
    /// to `on_text` as soon as the server sends it.
    ///
    /// Returns the same response [`generate`](Self::generate) would; its
    /// content is all the pieces joined, and its tool calls are the ones the
    /// server sent after them. If the call fails after some text
    /// arrived, that text has already been passed to `on_text`.
    pub async fn generate_stream(
        &self,
        req: &GenerateRequest,
        mut on_text: impl FnMut(&str),
    ) -> Result<GenerateResponse, ProviderError> {
        let mut body = IrRequest::new(self.model.as_str(), req);
        body.stream = true;
        let mut resp = self.post(body).await?;
        let status = resp.status().as_u16();
        let mut events = SseParser::default();
        let mut message = Message::text(Role::Assistant, "");
        while let Some(chunk) = resp.chunk().await.map_err(ProviderError::Http)? {
            for data in events.push(&chunk) {
                let event: StreamEventJson = serde_json::from_str(&data)
                    .map_err(|error| ProviderError::Malformed { status, error })?;
                match event {
                    StreamEventJson::TextDelta { text } => {
                        on_text(&text);
                        message.content.push_str(&text);
                    }
                    StreamEventJson::ToolCall(call) => message.tool_calls.push((&call).into()),
                    StreamEventJson::Stop { stop_reason, usage } => {
                        return Ok(GenerateResponse {
                            message,
                            stop_reason: (&stop_reason).into(),
                            usage: usage.into(),
                        });
                    }
                    StreamEventJson::Error { error } => {
                        return Err(ProviderError::Server {
                            status: error.kind.status().as_u16(),
                            kind: error.kind,
                            message: error.message,
                        });
                    }
                }
            }
        }
        Err(ProviderError::StreamEnded)
    }

    /// Sends `body` and returns the response if it succeeded. A refusal is
    /// read here, so both kinds of call report it the same way.
    async fn post(&self, body: IrRequest) -> Result<reqwest::Response, ProviderError> {
        let resp = self
            .client
            .post(&self.url)
            .json(&body)
            .send()
            .await
            .map_err(ProviderError::Http)?;
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let body = resp.bytes().await.map_err(ProviderError::Http)?;
        let err: ErrorBody =
            serde_json::from_slice(&body).map_err(|error| ProviderError::Malformed {
                status: status.as_u16(),
                error,
            })?;
        Err(ProviderError::Server {
            status: status.as_u16(),
            kind: err.error.kind,
            message: err.error.message,
        })
    }
}

/// Splits a server-sent event stream, arriving in arbitrary chunks, into the
/// `data` of each event.
///
/// Only what the IR stream uses is understood: `data:` lines (joined with
/// newlines when there are several) and the blank line that ends an event.
/// Other fields, such as the `event:` name (the data repeats it as `type`),
/// and comments are skipped.
#[derive(Debug, Default)]
struct SseParser {
    /// Bytes of the line not yet complete.
    line: Vec<u8>,
    /// Data of the event not yet complete.
    data: Option<String>,
}

impl SseParser {
    /// Adds `chunk`; returns the data of each event it completes.
    fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        let mut done = Vec::new();
        for &byte in chunk {
            if byte != b'\n' {
                self.line.push(byte);
                continue;
            }
            // Lines are split on `\n` bytes, which never occur inside a
            // UTF-8 character, so each line is whole text.
            let line = String::from_utf8_lossy(&self.line).into_owned();
            self.line.clear();
            let line = line.strip_suffix('\r').unwrap_or(&line);
            if line.is_empty() {
                done.extend(self.data.take());
            } else if let Some(value) = line.strip_prefix("data:") {
                let value = value.strip_prefix(' ').unwrap_or(value);
                match &mut self.data {
                    Some(data) => {
                        data.push('\n');
                        data.push_str(value);
                    }
                    None => self.data = Some(value.to_owned()),
                }
            }
        }
        done
    }
}

/// Why a [`ServerProvider`] call failed.
#[derive(Debug)]
pub enum ProviderError {
    /// The request did not reach the server, or the response did not come
    /// back, for example because no server listens at the address.
    Http(reqwest::Error),
    /// The server refused the request or failed to generate.
    Server {
        /// The HTTP status.
        status: u16,
        /// The server's error kind.
        kind: ErrorKind,
        /// The server's explanation.
        message: String,
    },
    /// A streamed reply ended before its final event, for example because
    /// the server stopped.
    StreamEnded,
    /// The server answered with a body that is not the IR wire format,
    /// which means it is not a matching `nerva-server`.
    Malformed {
        /// The HTTP status.
        status: u16,
        /// Why the body did not parse.
        error: serde_json::Error,
    },
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProviderError::Http(e) => write!(f, "inference server unreachable: {e}"),
            ProviderError::Server {
                status, message, ..
            } => write!(f, "inference server returned {status}: {message}"),
            ProviderError::StreamEnded => {
                write!(f, "inference server ended the reply before it was done")
            }
            ProviderError::Malformed { status, error } => {
                write!(
                    f,
                    "inference server sent an unexpected {status} response: {error}"
                )
            }
        }
    }
}

impl std::error::Error for ProviderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ProviderError::Http(e) => Some(e),
            ProviderError::Malformed { error, .. } => Some(error),
            ProviderError::Server { .. } | ProviderError::StreamEnded => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_joins_base_and_path() {
        for base in ["http://127.0.0.1:8080", "http://127.0.0.1:8080/"] {
            let p = ServerProvider::new(base, "m");
            assert_eq!(p.url, "http://127.0.0.1:8080/nerva/v1/generate");
            assert_eq!(p.model(), "m");
        }
    }

    #[test]
    fn sse_events_split_across_chunks() {
        let stream =
            "event: text_delta\r\ndata: {\"a\":\r\ndata: 1}\r\n\r\n: comment\n\ndata: é\n\n";
        // Byte by byte, which also splits `é` in the middle.
        let mut p = SseParser::default();
        let events: Vec<String> = stream.bytes().flat_map(|b| p.push(&[b])).collect();
        assert_eq!(events, ["{\"a\":\n1}", "é"]);
        // All at once.
        let mut p = SseParser::default();
        assert_eq!(p.push(stream.as_bytes()), events);
        // An event without its blank line is not complete.
        assert!(SseParser::default().push(b"data: x\n").is_empty());
    }
}
