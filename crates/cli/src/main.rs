//! `nerva`: chat with a model served by a running `nerva-server`.
//!
//! A plain line REPL over [`harness_core::session::Sessions`]: each line is
//! either a `/command` or a user turn, and the reply is printed as the
//! server streams it. A full-screen TUI comes later.

mod args;
mod repl;

use std::io::{self, BufRead, IsTerminal, Write};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use harness_core::provider::{ProviderError, Role, ServerProvider, StopReason};
use harness_core::session::{Approval, Event, SessionId, Sessions, TurnEnd, TurnEndReason};

use args::{Args, Cli};
use repl::{Command, Input, TrimStream};

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match args::parse(&argv) {
        Ok(Cli::Help) => {
            println!("{}", args::usage());
            return ExitCode::SUCCESS;
        }
        Ok(Cli::Version) => {
            println!("nerva {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Ok(Cli::Chat(a)) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{}", args::usage());
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The chat loop. Returns on `/quit` or end of input.
fn run(args: &Args) -> io::Result<()> {
    // harness-core is async (HTTP via reqwest); the loop blocks on stdin,
    // so it drives each call to completion on this runtime.
    let rt = tokio::runtime::Runtime::new()?;
    let provider = ServerProvider::new(&args.server, args.model.as_str());
    let mut sessions = Sessions::new();
    let mut current = sessions.create(provider.clone(), args.config.clone(), None);
    let style = Style::detect();

    println!(
        "nerva {}: chatting with `{}` at {}. /help for commands, /quit to leave.",
        env!("CARGO_PKG_VERSION"),
        args.model,
        args.server
    );
    println!("session {current}");

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("{}", style.prompt("you> "));
        io::stdout().flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            // End of input (Ctrl-D, or Ctrl-Z then Enter on Windows).
            println!();
            return Ok(());
        }
        match repl::parse_line(&line) {
            Input::Empty => {}
            Input::Message(text) => {
                let Some(session) = sessions.get_mut(&current) else {
                    // `current` always names a session in the store: it is
                    // only ever set to an id the store just returned.
                    unreachable!("current session {current} missing");
                };
                let mut spinner = Some(Spinner::start());
                let mut out = TrimStream::default();
                let started = Instant::now();
                let on_event = |event| {
                    let Event::Text(piece) = event else {
                        return;
                    };
                    let Some(text) = out.push(&piece) else {
                        return;
                    };
                    if let Some(s) = spinner.take() {
                        s.stop();
                        print!("{}", style.prompt("nerva> "));
                    }
                    print!("{text}");
                    // A failed flush only delays the text; it shows with
                    // the next one or the newline after the reply.
                    let _ = io::stdout().flush();
                };
                let result = rt.block_on(session.send_turn(
                    text,
                    on_event,
                    |_| Approval::Deny,
                    std::future::pending(),
                ));
                if let Some(s) = spinner.take() {
                    s.stop();
                    if result.is_ok() {
                        // The reply had no text.
                        print!("{}", style.prompt("nerva> "));
                    }
                }
                if result.is_ok() || out.started() {
                    println!();
                }
                match result {
                    Ok(reply) => print_footer(&style, &reply, started.elapsed()),
                    Err(e) => print_error(&style, &e, args),
                }
            }
            Input::Command(cmd) => {
                if let Flow::Quit = command(cmd, &mut sessions, &mut current, &provider, args) {
                    return Ok(());
                }
            }
        }
    }
}

enum Flow {
    Continue,
    Quit,
}

fn command(
    cmd: Command<'_>,
    sessions: &mut Sessions,
    current: &mut SessionId,
    provider: &ServerProvider,
    args: &Args,
) -> Flow {
    match cmd {
        Command::Help => println!("{}", repl::HELP),
        Command::Quit => return Flow::Quit,
        Command::Clear => {
            if let Some(s) = sessions.get_mut(current) {
                s.clear();
            }
            println!("cleared session {current}");
        }
        Command::New => {
            *current = sessions.create(provider.clone(), args.config.clone(), None);
            println!("session {current}");
        }
        Command::Sessions => {
            for id in sessions.ids() {
                let turns = sessions.get(id).map_or(0, |s| {
                    s.history().iter().filter(|m| m.role == Role::User).count()
                });
                let mark = if id == current { '*' } else { ' ' };
                println!("{mark} {id}  {turns} turn(s)");
            }
        }
        Command::Switch(id) => match sessions.find(id) {
            Some(id) => {
                *current = id.clone();
                println!("session {current}");
            }
            None => println!("no session {id}; /sessions lists them"),
        },
        Command::Invalid(why) => println!("{why}"),
    }
    Flow::Continue
}

/// The line after a reply: token counts, time, and whether it was cut off.
fn print_footer(style: &Style, reply: &TurnEnd, took: Duration) {
    let mut footer = format!(
        "[in {} / out {} tokens, {:.1}s]",
        reply.usage.input_tokens,
        reply.usage.output_tokens,
        took.as_secs_f64()
    );
    if reply.reason == TurnEndReason::Done(StopReason::MaxTokens) {
        footer.push_str(" reply cut off at --max-tokens");
    }
    println!("{}", style.dim(&footer));
}

fn print_error(style: &Style, e: &ProviderError, args: &Args) {
    let hint = match e {
        ProviderError::Http(_) => format!(
            "\nis nerva-server running at {}? Start it, or pass --server.",
            args.server
        ),
        ProviderError::Server { status: 404, .. } => format!(
            "\n--model `{}` must match the name nerva-server was started with (--name).",
            args.model
        ),
        ProviderError::Server { status: 400, .. } => {
            "\nif the conversation no longer fits the context, /clear or /new.".into()
        }
        _ => String::new(),
    };
    eprintln!("{}", style.error(&format!("error: {e}{hint}")));
}

/// ANSI styling, used only when the output is a terminal.
struct Style {
    out: bool,
    err: bool,
}

impl Style {
    fn detect() -> Self {
        Style {
            out: io::stdout().is_terminal(),
            err: io::stderr().is_terminal(),
        }
    }

    fn paint(on: bool, code: &str, s: &str) -> String {
        if on {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_owned()
        }
    }

    fn prompt(&self, s: &str) -> String {
        Self::paint(self.out, "1", s)
    }

    fn dim(&self, s: &str) -> String {
        Self::paint(self.out, "2", s)
    }

    fn error(&self, s: &str) -> String {
        Self::paint(self.err, "31", s)
    }
}

/// "thinking…" with elapsed seconds on stderr until a reply's first text
/// arrives.
/// Nothing is drawn when stderr is not a terminal.
struct Spinner {
    done: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Spinner {
    fn start() -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let thread = io::stderr().is_terminal().then(|| {
            let done = Arc::clone(&done);
            thread::spawn(move || {
                let started = Instant::now();
                while !done.load(Ordering::Relaxed) {
                    eprint!("\rthinking… {:.0}s ", started.elapsed().as_secs_f64());
                    thread::sleep(Duration::from_millis(100));
                }
                // Erase the line so the reply starts clean.
                eprint!("\r\x1b[2K");
            })
        });
        Spinner { done, thread }
    }

    fn stop(mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            // The spinner thread only prints; if it panicked there is
            // nothing to recover, so its result is ignored.
            let _ = t.join();
        }
    }
}
