//! `nerva` command-line entry point.
//!
//! The interactive REPL/TUI will live here. For now it only reports its version.

fn main() {
    println!("nerva {}", env!("CARGO_PKG_VERSION"));
}
