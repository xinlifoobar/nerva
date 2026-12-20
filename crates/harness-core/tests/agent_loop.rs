//! The agent loop of `Session::send_turn` against a scripted IR server,
//! which answers each request with the next canned reply, and test tools.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use harness_core::provider::{ProviderError, Role, ServerProvider, StopReason, ToolSpec};
use harness_core::sandbox::{Limits, Sandbox};
use harness_core::session::{Approval, Event, SessionConfig, Sessions, TurnEndReason};
use harness_core::tool::{Tool, ToolContext, ToolFuture, ToolOutput, Toolbox};
use inference_server::ir::{
    self, ErrorBody, IrRequest, StopReasonJson, StreamEventJson, ToolCallJson, UsageJson,
};
use serde_json::{Value, json};

/// One canned answer of the scripted server.
enum Script {
    /// These events, as a stream.
    Events(Vec<StreamEventJson>),
    /// A 500 error.
    Fail,
    /// No answer for a minute.
    Hang,
}

fn stop(stop_reason: StopReasonJson) -> StreamEventJson {
    StreamEventJson::Stop {
        stop_reason,
        usage: UsageJson {
            input_tokens: 10,
            output_tokens: 2,
        },
    }
}

fn says(text: &str) -> Script {
    Script::Events(vec![
        StreamEventJson::TextDelta { text: text.into() },
        stop(StopReasonJson::EndTurn),
    ])
}

fn calls(calls: &[(&str, &str, Value)]) -> Script {
    let mut events: Vec<StreamEventJson> = calls
        .iter()
        .map(|(id, name, arguments)| {
            StreamEventJson::ToolCall(ToolCallJson {
                id: (*id).into(),
                name: (*name).into(),
                arguments: arguments.clone(),
            })
        })
        .collect();
    events.push(stop(StopReasonJson::ToolUse));
    Script::Events(events)
}

#[derive(Default)]
struct Scripted {
    replies: Mutex<VecDeque<Script>>,
    requests: Mutex<Vec<IrRequest>>,
}

async fn generate(State(s): State<Arc<Scripted>>, body: String) -> Response {
    let req: IrRequest = serde_json::from_str(&body).unwrap();
    assert!(req.stream, "the loop streams every model call");
    s.requests.lock().unwrap().push(req);
    let next = s.replies.lock().unwrap().pop_front();
    match next.expect("the loop asked for more replies than were scripted") {
        Script::Events(events) => {
            let body: String = events
                .iter()
                .map(|e| format!("event: {}\ndata: {}\n\n", e.name(), json!(e)))
                .collect();
            ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
        }
        Script::Fail => {
            let body: ErrorBody = serde_json::from_value(json!({
                "error": { "type": "internal", "message": "boom" },
            }))
            .unwrap();
            (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(body)).into_response()
        }
        Script::Hang => {
            tokio::time::sleep(Duration::from_secs(60)).await;
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// Starts a scripted server and returns it and its base URL.
async fn serve(replies: Vec<Script>) -> (Arc<Scripted>, String) {
    let state = Arc::new(Scripted {
        replies: Mutex::new(replies.into()),
        ..Scripted::default()
    });
    let app = Router::new()
        .route(ir::PATH, post(generate))
        .with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (state, format!("http://{addr}"))
}

/// A test tool: `echo` returns its `text` argument; `guarded` does the same
/// but needs approval; `slow` waits until cancelled; `big` returns 20 KiB.
struct TestTool {
    name: &'static str,
    runs: Arc<AtomicUsize>,
}

impl Tool for TestTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name.into(),
            description: String::new(),
            parameters: r#"{"type":"object"}"#.into(),
        }
    }

    fn needs_approval(&self) -> bool {
        self.name == "guarded"
    }

    fn call<'a>(&'a self, args: Value, cx: &'a ToolContext) -> ToolFuture<'a> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            match self.name {
                "slow" => {
                    cx.cancelled().await;
                    ToolOutput::ok("stopped")
                }
                "big" => ToolOutput::ok("x".repeat(20 * 1024)),
                _ => ToolOutput::ok(args["text"].as_str().unwrap_or_default()),
            }
        })
    }
}

/// The tools, and how many times each ran, by name.
fn toolbox() -> (Toolbox, impl Fn(&str) -> usize) {
    let names = ["echo", "guarded", "slow", "big"];
    let counters: Vec<Arc<AtomicUsize>> = names.iter().map(|_| Arc::default()).collect();
    let tools = names
        .iter()
        .zip(&counters)
        .map(|(&name, runs)| {
            Box::new(TestTool {
                name,
                runs: Arc::clone(runs),
            }) as Box<dyn Tool>
        })
        .collect();
    let sandbox = Sandbox::new(std::env::temp_dir(), Limits::default()).unwrap();
    let runs = move |name: &str| {
        let i = names.iter().position(|&n| n == name).unwrap();
        counters[i].load(Ordering::SeqCst)
    };
    (Toolbox::new(tools, sandbox), runs)
}

fn config() -> SessionConfig {
    SessionConfig {
        max_steps: 3,
        ..SessionConfig::default()
    }
}

/// The events of a turn, simplified for comparing: `text:...`,
/// `call:NAME`, `result:CONTENT` (`error:CONTENT` for failures).
fn event_names(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .map(|e| match e {
            Event::Text(t) => format!("text:{t}"),
            Event::ToolCall(c) => format!("call:{}", c.name),
            Event::ToolResult { output, .. } if output.is_error => {
                format!("error:{}", output.content)
            }
            Event::ToolResult { output, .. } => format!("result:{}", output.content),
        })
        .collect()
}

#[tokio::test]
async fn a_call_then_an_answer() {
    let (server, url) = serve(vec![
        calls(&[("call_1", "echo", json!({ "text": "hi" }))]),
        says("It said hi."),
    ])
    .await;
    let (tools, runs) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let s = store.get_mut(&id).unwrap();

    let mut events = Vec::new();
    let end = s
        .send_turn(
            "Say hi",
            |e| events.push(e),
            |_| panic!("echo needs no approval"),
            std::future::pending(),
        )
        .await
        .unwrap();
    assert_eq!(end.reason, TurnEndReason::Done(StopReason::EndTurn));
    assert_eq!(end.text, "It said hi.");
    assert_eq!(end.usage.input_tokens, 20);
    assert_eq!(
        event_names(&events),
        ["call:echo", "result:hi", "text:It said hi."]
    );
    assert_eq!(runs("echo"), 1);

    let roles: Vec<Role> = s.history().iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        [Role::User, Role::Assistant, Role::Tool, Role::Assistant]
    );
    assert_eq!(s.history()[2].tool_call_id.as_deref(), Some("call_1"));

    // Every request offers the tools; the second carries the result.
    let requests = server.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let names: Vec<&str> = requests[0].tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["echo", "guarded", "slow", "big"]);
    let last = requests[1].messages.last().unwrap();
    assert_eq!(last.content, "hi");
    assert_eq!(last.tool_call_id.as_deref(), Some("call_1"));
}

#[tokio::test]
async fn declined_and_unknown_calls_are_results_the_model_reads() {
    let (_server, url) = serve(vec![
        calls(&[
            ("call_1", "guarded", json!({ "text": "x" })),
            ("call_2", "nope", json!({})),
        ]),
        says("Ok."),
    ])
    .await;
    let (tools, runs) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let mut events = Vec::new();
    let mut asked = Vec::new();
    let end = store
        .get_mut(&id)
        .unwrap()
        .send_turn(
            "Go",
            |e| events.push(e),
            |c| {
                asked.push(c.name.clone());
                Approval::Deny
            },
            std::future::pending(),
        )
        .await
        .unwrap();
    assert_eq!(end.reason, TurnEndReason::Done(StopReason::EndTurn));
    assert_eq!(asked, ["guarded"]);
    assert_eq!(runs("guarded"), 0);
    assert_eq!(
        event_names(&events),
        [
            "call:guarded",
            "error:The user declined this call.",
            "call:nope",
            "error:There is no tool named `nope`.",
            "text:Ok.",
        ]
    );
}

#[tokio::test]
async fn allow_is_not_remembered_but_allow_for_session_is() {
    let guarded = || calls(&[("c", "guarded", json!({ "text": "x" }))]);
    let (_server, url) = serve(vec![
        guarded(),
        says("1"),
        guarded(),
        says("2"),
        guarded(),
        says("3"),
        guarded(),
        says("4"),
    ])
    .await;
    let (tools, runs) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let s = store.get_mut(&id).unwrap();
    let mut asked = 0;
    for answer in [Approval::Allow, Approval::AllowForSession] {
        s.send_turn(
            "Go",
            |_| {},
            |_| {
                asked += 1;
                answer
            },
            std::future::pending(),
        )
        .await
        .unwrap();
    }
    assert_eq!(asked, 2, "Allow did not cover the second turn");
    for _ in 0..2 {
        s.send_turn(
            "Go",
            |_| {},
            |_| panic!("allowed for the session"),
            std::future::pending(),
        )
        .await
        .unwrap();
    }
    assert_eq!(runs("guarded"), 4);
}

#[tokio::test]
async fn the_step_limit_ends_a_turn() {
    let echo = |say: &str| {
        let Script::Events(mut events) = calls(&[("c", "echo", json!({ "text": "again" }))]) else {
            unreachable!()
        };
        events.insert(0, StreamEventJson::TextDelta { text: say.into() });
        Script::Events(events)
    };
    let (server, url) = serve(vec![echo("One"), echo("Two"), echo("Three")]).await;
    let (tools, runs) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let end = store.get_mut(&id).unwrap().send("Loop").await.unwrap();
    assert_eq!(end.reason, TurnEndReason::StepLimit);
    assert_eq!(end.text, "Three");
    assert_eq!(runs("echo"), 3);
    assert_eq!(server.requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn completed_steps_stay_when_a_later_model_call_fails() {
    let (_server, url) = serve(vec![
        calls(&[("call_1", "echo", json!({ "text": "done" }))]),
        Script::Fail,
    ])
    .await;
    let (tools, _) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let s = store.get_mut(&id).unwrap();
    let err = s.send("Go").await.unwrap_err();
    assert!(matches!(err, ProviderError::Server { status: 500, .. }));
    // The call ran, so the model must hear about it next time.
    let roles: Vec<Role> = s.history().iter().map(|m| m.role).collect();
    assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool]);
}

#[tokio::test]
async fn a_failed_first_step_leaves_history_unchanged() {
    let (_server, url) = serve(vec![Script::Fail]).await;
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), None);
    let s = store.get_mut(&id).unwrap();
    assert!(s.send("Go").await.is_err());
    assert!(s.history().is_empty());
}

#[tokio::test]
async fn cancel_during_a_model_call() {
    let (_server, url) = serve(vec![Script::Hang]).await;
    let (tools, _) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let s = store.get_mut(&id).unwrap();
    let end = s
        .send_turn(
            "Go",
            |_| {},
            |_| Approval::Deny,
            tokio::time::sleep(Duration::from_millis(100)),
        )
        .await
        .unwrap();
    assert_eq!(end.reason, TurnEndReason::Cancelled);
    assert!(s.history().is_empty());
}

#[tokio::test]
async fn cancel_during_a_tool_call() {
    let (_server, url) = serve(vec![calls(&[
        ("call_1", "slow", json!({})),
        ("call_2", "echo", json!({ "text": "late" })),
    ])])
    .await;
    let (tools, runs) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    let s = store.get_mut(&id).unwrap();
    let mut events = Vec::new();
    let end = s
        .send_turn(
            "Go",
            |e| events.push(e),
            |_| Approval::Deny,
            tokio::time::sleep(Duration::from_millis(100)),
        )
        .await
        .unwrap();
    assert_eq!(end.reason, TurnEndReason::Cancelled);
    // The slow tool saw the cancellation and stopped; the next call did
    // not run, and both have results so the model sees what happened.
    assert_eq!(runs("echo"), 0);
    assert_eq!(
        event_names(&events),
        [
            "call:slow",
            "error:The user cancelled this call. Output so far:\nstopped",
            "call:echo",
            "error:Not run: the user cancelled the turn.",
        ]
    );
    let roles: Vec<Role> = s.history().iter().map(|m| m.role).collect();
    assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool, Role::Tool]);
}

#[tokio::test]
async fn long_results_are_cut_before_the_model_reads_them() {
    let (server, url) = serve(vec![calls(&[("c", "big", json!({}))]), says("Ok.")]).await;
    let (tools, _) = toolbox();
    let mut store = Sessions::new();
    let id = store.create(ServerProvider::new(&url, "m"), config(), Some(tools));
    store.get_mut(&id).unwrap().send("Go").await.unwrap();
    let requests = server.requests.lock().unwrap();
    let result = &requests[1].messages.last().unwrap().content;
    assert!(result.len() < 17 * 1024, "{}", result.len());
    assert!(result.ends_with(&format!("[output cut at 16384 of {} bytes]", 20 * 1024)));
}
