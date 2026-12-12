//! Calling a model: the harness asks `inference-server` over HTTP.
//!
//! The harness never loads a model itself. It sends an IR
//! [`GenerateRequest`] to a running `nerva-server` at its IR endpoint
//! (`POST /nerva/v1/generate`) and gets a [`GenerateResponse`] back. The JSON
//! types come from [`inference_server::ir`], the same ones the server
//! parses with, so the two sides share one wire format.

use std::fmt;

use inference_server::ir::{ErrorBody, ErrorKind, IrRequest, IrResponse};

pub use inference_server::ir::{
    GenerateRequest, GenerateResponse, Message, Role, SamplingParams, StopReason, Usage,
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
        let resp = self
            .client
            .post(&self.url)
            .json(&IrRequest::new(self.model.as_str(), req))
            .send()
            .await
            .map_err(ProviderError::Http)?;
        let status = resp.status();
        let body = resp.bytes().await.map_err(ProviderError::Http)?;
        let malformed = |error| ProviderError::Malformed {
            status: status.as_u16(),
            error,
        };
        if status.is_success() {
            let resp: IrResponse = serde_json::from_slice(&body).map_err(malformed)?;
            Ok(resp.to_ir())
        } else {
            let err: ErrorBody = serde_json::from_slice(&body).map_err(malformed)?;
            Err(ProviderError::Server {
                status: status.as_u16(),
                kind: err.error.kind,
                message: err.error.message,
            })
        }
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
            ProviderError::Server { .. } => None,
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
}
