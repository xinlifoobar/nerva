//! What a tool is, and the set of them a session may use.
//!
//! `harness-core` defines tools and runs them; `harness-plugin` provides
//! them. A tool reaches processes and the filesystem only through its
//! [`ToolContext`], so plugins never depend on `agent-sandbox` themselves.
//! See `docs/tool-use.md`.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::watch;

use crate::provider::ToolSpec;
use crate::sandbox::Sandbox;

/// The future a [`Tool::call`] returns. Boxed because `async fn` in a trait
/// cannot be called through `dyn Tool`.
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>>;

/// A tool the model may call.
pub trait Tool: Send + Sync {
    /// Name, description and argument schema, as sent to the model.
    fn spec(&self) -> ToolSpec;

    /// Whether the front end must approve each call before it runs.
    fn needs_approval(&self) -> bool;

    /// Runs one call. `args` has been checked to be a JSON object.
    ///
    /// A tool's own failure (a missing file, a non-zero exit) is an output
    /// with [`ToolOutput::is_error`] set, which the model reads and can
    /// react to, not an error of the harness.
    fn call<'a>(&'a self, args: Value, cx: &'a ToolContext) -> ToolFuture<'a>;
}

/// What a tool may use while it runs.
#[derive(Debug, Clone)]
pub struct ToolContext {
    /// Where commands run and files are found.
    pub sandbox: Sandbox,
    /// Becomes `true` when the user cancels the turn.
    pub cancel: watch::Receiver<bool>,
}

impl ToolContext {
    /// Resolves once the user cancels the turn, and never if they do not. A
    /// long-running tool passes it on, as `run_command` gives it to
    /// [`Sandbox::run`].
    pub fn cancelled(&self) -> impl Future<Output = ()> + Send + 'static {
        let mut cancel = self.cancel.clone();
        async move {
            // An error means the turn is over and its sender gone: nothing
            // can cancel any more.
            if cancel.wait_for(|&c| c).await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }
}

/// The result of one call, sent to the model as a `tool` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutput {
    /// What the model reads.
    pub content: String,
    /// The call failed; `content` says why.
    pub is_error: bool,
}

impl ToolOutput {
    /// A successful result.
    pub fn ok(content: impl Into<String>) -> Self {
        ToolOutput {
            content: content.into(),
            is_error: false,
        }
    }

    /// A failed one.
    pub fn error(content: impl Into<String>) -> Self {
        ToolOutput {
            content: content.into(),
            is_error: true,
        }
    }
}

/// The tools a session may call, and the sandbox they run in. Cheap to
/// clone: a front end makes one and gives a clone to every session.
#[derive(Clone)]
pub struct Toolbox {
    tools: Arc<[Box<dyn Tool>]>,
    sandbox: Sandbox,
}

impl Toolbox {
    /// A toolbox of `tools`, running in `sandbox`.
    pub fn new(tools: Vec<Box<dyn Tool>>, sandbox: Sandbox) -> Self {
        Toolbox {
            tools: tools.into(),
            sandbox,
        }
    }

    /// The specs sent to the model with each request.
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    /// The tool called `name`.
    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.spec().name == name)
            .map(|t| t.as_ref())
    }

    /// The sandbox tools run in.
    pub fn sandbox(&self) -> &Sandbox {
        &self.sandbox
    }
}

impl fmt::Debug for Toolbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<String> = self.tools.iter().map(|t| t.spec().name).collect();
        f.debug_struct("Toolbox")
            .field("tools", &names)
            .field("sandbox", &self.sandbox)
            .finish()
    }
}
