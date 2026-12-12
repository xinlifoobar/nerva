//! A real `inference-server` on loopback, running the tiny fixture model from
//! the `inference` crate, shared by the integration tests.

use std::sync::Arc;

use inference::{ChatTemplate, Tokenizer};
use inference_server::{AppState, Generator, router};
use serde_json::{Value, json};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/qwen3-tiny.gguf"
);
/// The name the test server serves its model under.
pub const NAME: &str = "tiny";
/// The fixture model has no chat template, so the test uses Qwen3's.
const TEMPLATE: &str = include_str!("../../../inference/tests/qwen3_chat_template.jinja");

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
pub async fn serve() -> String {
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
