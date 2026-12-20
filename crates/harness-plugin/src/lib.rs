//! Official plugin collection for Nerva.
//!
//! This crate will own the plugin API, tool registration and discovery, and
//! the plugin lifecycle. See `docs/architecture.md`. For now it provides the
//! first official tools, which [`official_tools`] returns:
//!
//! - [`ReadFile`] (`read_file`) reads a text file inside the sandbox root.
//! - [`RunCommand`] (`run_command`) runs a shell command in the sandbox, and
//!   needs the user's approval for each call.
//!
//! Tools reach files and processes only through
//! [`harness_core::tool::ToolContext`], never through `agent-sandbox`
//! directly. See `docs/tool-use.md`.

mod read_file;
mod run_command;

use harness_core::tool::Tool;

pub use read_file::ReadFile;
pub use run_command::RunCommand;

/// Every official tool, for a [`harness_core::tool::Toolbox`].
pub fn official_tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(ReadFile), Box::new(RunCommand)]
}
