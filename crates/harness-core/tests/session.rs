//! `Session` and `Sessions` against a real `inference-server` on loopback.

mod common;

use common::{NAME, serve};
use harness_core::provider::{ProviderError, Role, SamplingParams, ServerProvider};
use harness_core::session::{SessionConfig, Sessions};

fn config() -> SessionConfig {
    SessionConfig {
        system: Some("Be brief.".into()),
        max_tokens: 4,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
        },
        ..SessionConfig::default()
    }
}

#[tokio::test]
async fn turns_accumulate_in_history() {
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&serve().await, NAME), config(), None);
    let s = store.get_mut(&id).unwrap();

    let first = s.send("Hi").await.unwrap();
    let second = s.send("Again").await.unwrap();
    // The second request carries the first turn, so its prompt is longer.
    assert!(second.usage.input_tokens > first.usage.input_tokens);

    let roles: Vec<Role> = s.history().iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        [Role::User, Role::Assistant, Role::User, Role::Assistant]
    );
    assert_eq!(s.history()[0].content, "Hi");
    assert_eq!(s.history()[1].content, first.text);
    assert_eq!(s.history()[3].content, second.text);

    s.clear();
    assert!(s.history().is_empty());
}

#[tokio::test]
async fn failed_turn_leaves_history_unchanged() {
    let base = serve().await;
    let mut store = Sessions::new();
    let good = store.create(ServerProvider::new(&base, NAME), config(), None);
    let wrong = store.create(ServerProvider::new(&base, "other"), config(), None);

    store.get_mut(&good).unwrap().send("Hi").await.unwrap();
    let s = store.get_mut(&wrong).unwrap();
    assert!(matches!(
        s.send("Hi").await,
        Err(ProviderError::Server { status: 404, .. })
    ));
    assert!(s.history().is_empty());
    // The other session is unaffected.
    assert_eq!(store.get(&good).unwrap().history().len(), 2);
}

#[tokio::test]
async fn sessions_keep_separate_histories() {
    let provider = ServerProvider::new(&serve().await, NAME);
    let mut store = Sessions::new();
    let a = store.create(provider.clone(), config(), None);
    let b = store.create(provider, config(), None);

    store.get_mut(&a).unwrap().send("Hi").await.unwrap();
    store.get_mut(&a).unwrap().send("Again").await.unwrap();
    store.get_mut(&b).unwrap().send("Hello").await.unwrap();

    assert_eq!(store.get(&a).unwrap().history().len(), 4);
    let b_history = store.get(&b).unwrap().history();
    assert_eq!(b_history.len(), 2);
    assert_eq!(b_history[0].content, "Hello");
}
