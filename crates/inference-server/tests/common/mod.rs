//! Helpers shared by the integration tests.

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::Value;
use tower::ServiceExt;

/// Sends `body` to `POST /v1/messages` and returns the status and JSON body.
pub async fn post_messages(app: Router, body: impl Into<Body>) -> (StatusCode, Value) {
    post_json(app, "/v1/messages", body).await
}

/// Sends `body` to `POST path` and returns the status and JSON body.
pub async fn post_json(app: Router, path: &str, body: impl Into<Body>) -> (StatusCode, Value) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .body(body.into())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

/// Sends `body` to `POST path` and returns the status and, for a stream, its
/// server-sent events as (name, JSON data) pairs. A non-stream response comes
/// back as one event named `json`.
pub async fn post_sse(
    app: Router,
    path: &str,
    body: impl Into<Body>,
) -> (StatusCode, Vec<(String, Value)>) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .body(body.into())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let is_stream = resp
        .headers()
        .get("content-type")
        .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"));
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    if !is_stream {
        return (
            status,
            vec![("json".into(), serde_json::from_slice(&bytes).unwrap())],
        );
    }
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let events = text
        .split("\n\n")
        .filter(|block| !block.trim().is_empty())
        .map(|block| {
            let mut name = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event:") {
                    name = v.trim_start().to_string();
                } else if let Some(v) = line.strip_prefix("data:") {
                    data.push_str(v.strip_prefix(' ').unwrap_or(v));
                }
            }
            (name, serde_json::from_str(&data).unwrap())
        })
        .collect();
    (status, events)
}
