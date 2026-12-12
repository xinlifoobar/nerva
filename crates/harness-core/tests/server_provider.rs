//! `ServerProvider` against a real `inference-server` on loopback, running
//! the tiny fixture model from the `inference` crate.

mod common;

use common::{NAME, serve};
use harness_core::provider::{
    GenerateRequest, Message, ProviderError, Role, SamplingParams, ServerProvider, StopReason,
};
use inference_server::ir::ErrorKind;

fn request(max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        messages: vec![Message {
            role: Role::User,
            content: "Hi".into(),
        }],
        max_tokens,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
        },
        stop: vec![],
    }
}

#[tokio::test]
async fn generates_through_the_server() {
    let provider = ServerProvider::new(&serve().await, NAME);
    let a = provider.generate(&request(8)).await.unwrap();
    assert_eq!(a.message.role, Role::Assistant);
    assert!(a.usage.input_tokens > 0);
    match a.stop_reason {
        StopReason::MaxTokens => assert_eq!(a.usage.output_tokens, 8),
        StopReason::EndTurn => assert!(a.usage.output_tokens < 8),
        other => panic!("unexpected stop reason {other:?}"),
    }
    // Greedy, so a second call gives the same reply.
    let b = provider.generate(&request(8)).await.unwrap();
    assert_eq!(a, b);
}

#[tokio::test]
async fn server_errors_are_reported() {
    let base = serve().await;

    let wrong = ServerProvider::new(&base, "other");
    match wrong.generate(&request(4)).await {
        Err(ProviderError::Server { status, kind, .. }) => {
            assert_eq!((status, kind), (404, ErrorKind::NotFound));
        }
        other => panic!("expected a 404, got {other:?}"),
    }

    let mut bad = request(4);
    bad.max_tokens = 0;
    match ServerProvider::new(&base, NAME).generate(&bad).await {
        Err(ProviderError::Server {
            status,
            kind,
            message,
        }) => {
            assert_eq!((status, kind), (400, ErrorKind::InvalidRequest));
            assert!(message.contains("max_tokens"), "{message}");
        }
        other => panic!("expected a 400, got {other:?}"),
    }
}

#[tokio::test]
async fn unreachable_server_is_an_http_error() {
    // Bind and drop a listener so the port is known to be closed.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let provider = ServerProvider::new(&format!("http://{addr}"), NAME);
    assert!(matches!(
        provider.generate(&request(4)).await,
        Err(ProviderError::Http(_))
    ));
}

#[tokio::test]
async fn streams_the_same_reply() {
    let provider = ServerProvider::new(&serve().await, NAME);
    let whole = provider.generate(&request(16)).await.unwrap();
    let mut pieces = Vec::new();
    let streamed = provider
        .generate_stream(&request(16), |t| pieces.push(t.to_owned()))
        .await
        .unwrap();
    assert_eq!(streamed, whole);
    assert!(!pieces.is_empty());
    assert_eq!(pieces.concat(), whole.message.content);
}

#[tokio::test]
async fn stream_refusals_are_server_errors() {
    let wrong = ServerProvider::new(&serve().await, "other");
    match wrong.generate_stream(&request(4), |_| {}).await {
        Err(ProviderError::Server { status, kind, .. }) => {
            assert_eq!((status, kind), (404, ErrorKind::NotFound));
        }
        other => panic!("expected a 404, got {other:?}"),
    }
}
