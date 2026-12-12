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
