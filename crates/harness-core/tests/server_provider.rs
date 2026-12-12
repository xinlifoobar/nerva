//! `ServerProvider` against a real `inference-server` on loopback, running
//! the tiny fixture model from the `inference` crate.

use std::sync::Arc;

use harness_core::provider::{
    GenerateRequest, Message, ProviderError, Role, SamplingParams, ServerProvider, StopReason,
};
use inference::{ChatTemplate, Tokenizer};
use inference_server::ir::ErrorKind;
use inference_server::{AppState, Generator, router};
use serde_json::{Value, json};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/qwen3-tiny.gguf"
);
const NAME: &str = "tiny";
/// The fixture model has no chat template, so the test uses Qwen3's.
const TEMPLATE: &str = include_str!("../../inference/tests/qwen3_chat_template.jinja");

// Same test tokenizer as in inference-server's router tests.
/// A byte-level BPE without merges: one token per printable ASCII byte, plus
/// space, newline and the ChatML special tokens. 99 tokens, so every id is
/// inside the tiny model's 256-token vocabulary.
fn tokenizer() -> Tokenizer {
    // Byte-level BPE maps printable ASCII to itself, space to `Ġ` and
    // newline to `Ċ`.
    let mut vocab = serde_json::Map::new();
    let chars = (b'!'..=b'~').map(char::from).chain(['Ġ', 'Ċ']);
    for (id, c) in chars.enumerate() {
        vocab.insert(c.to_string(), json!(id));
    }
    let first_special = vocab.len();
    let added: Vec<Value> = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({
                "id": first_special + i, "content": t, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true,
            })
        })
        .collect();
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true,
    });
    let json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": [],
        },
    });
    Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap()
}

/// Starts a server on a free loopback port and returns its base URL.
async fn serve() -> String {
    let model = inference::load_file(MODEL).unwrap();
    let template = ChatTemplate::new(TEMPLATE, "", "<|im_end|>").unwrap();
    let app = router(Arc::new(AppState {
        model_name: NAME.into(),
        generator: Generator::new(model, Arc::new(tokenizer()), template, 256),
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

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
