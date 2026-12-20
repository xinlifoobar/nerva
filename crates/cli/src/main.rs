//! `nerva`: chat with a model served by a running `nerva-server`.
//!
//! A plain line REPL over [`harness_core::session::Sessions`]: each line is
//! either a `/command` or a user turn. A turn runs the agent loop with the
//! official tools in the work directory: replies are printed as the server
//! streams them, each tool call and a preview of its result are shown, and
//! a command runs only once the user allows it. A full-screen TUI comes
//! later.

mod args;
mod repl;

use std::cell::RefCell;
use std::io::{self, BufRead, IsTerminal, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use harness_core::provider::{ProviderError, Role, ServerProvider, StopReason, ToolCall};
use harness_core::sandbox::{Limits, Sandbox};
use harness_core::session::{Approval, Event, SessionId, Sessions, TurnEnd, TurnEndReason};
use harness_core::tool::{ToolOutput, Toolbox};
use tokio::sync::Notify;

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

/// Lines of a tool result shown under its call.
const PREVIEW_LINES: usize = 5;

/// The chat loop. Returns on `/quit` or end of input.
fn run(args: &Args) -> io::Result<()> {
    // harness-core is async (HTTP via reqwest); the loop blocks on stdin,
    // so it drives each call to completion on this runtime.
    let rt = tokio::runtime::Runtime::new()?;
    let provider = ServerProvider::new(&args.server, args.model.as_str());
    let sandbox = Sandbox::new(args.workdir.clone(), Limits::default())
        .map_err(|e| io::Error::other(format!("--workdir {}: {e}", args.workdir.display())))?;
    let workdir = sandbox.root().display().to_string();
    let toolbox = Toolbox::new(harness_plugin::official_tools(), sandbox);
    let mut sessions = Sessions::new();
    let mut current = sessions.create(provider.clone(), args.config.clone(), Some(toolbox.clone()));
    let style = Style::detect();
    let turn_cancel = watch_ctrl_c(&rt);

    println!(
        "nerva {}: chatting with `{}` at {}. /help for commands, /quit to leave.",
        env!("CARGO_PKG_VERSION"),
        args.model,
        args.server
    );
    println!("tools work in {workdir}; commands run only once you allow them.");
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
                let cancel = Arc::new(Notify::new());
                *lock(&turn_cancel) = Some(Arc::clone(&cancel));
                let ui = RefCell::new(TurnUi::new(&style));
                let started = Instant::now();
                let result = rt.block_on(session.send_turn(
                    text,
                    |event| ui.borrow_mut().event(event),
                    |call| ui.borrow_mut().approve(call),
                    cancel.notified(),
                ));
                *lock(&turn_cancel) = None;
                ui.into_inner().finish();
                match result {
                    Ok(end) => print_footer(&style, &end, started.elapsed(), args),
                    Err(e) => print_error(&style, &e, args),
                }
            }
            Input::Command(cmd) => {
                if let Flow::Quit =
                    command(cmd, &mut sessions, &mut current, &provider, &toolbox, args)
                {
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
    toolbox: &Toolbox,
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
            *current =
                sessions.create(provider.clone(), args.config.clone(), Some(toolbox.clone()));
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

/// The turn's cancel signal while one runs, for the Ctrl-C handler.
type TurnCancel = Arc<Mutex<Option<Arc<Notify>>>>;

/// Locks `m`. The lock is only held to swap an `Option`, which cannot
/// leave it inconsistent, so a poisoned lock is used as it is.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Handles Ctrl-C: during a turn it cancels the turn; at the prompt it
/// leaves, as it did before a handler replaced the default one.
fn watch_ctrl_c(rt: &tokio::runtime::Runtime) -> TurnCancel {
    let turn: TurnCancel = Arc::default();
    let watched = Arc::clone(&turn);
    rt.spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            let running = lock(&watched).clone();
            match running {
                Some(cancel) => cancel.notify_one(),
                None => {
                    println!();
                    std::process::exit(130);
                }
            }
        }
    });
    turn
}

/// Draws one turn as it happens: the model's text, each tool call, the
/// approval prompt, and a preview of each result.
struct TurnUi<'a> {
    style: &'a Style,
    spinner: Option<Spinner>,
    /// The current model reply's text, trimmed as it streams.
    out: TrimStream,
    /// The cursor is not at the start of a line.
    mid_line: bool,
}

impl<'a> TurnUi<'a> {
    fn new(style: &'a Style) -> Self {
        TurnUi {
            style,
            spinner: Some(Spinner::start("thinking")),
            out: TrimStream::default(),
            mid_line: false,
        }
    }

    fn stop_spinner(&mut self) {
        if let Some(s) = self.spinner.take() {
            s.stop();
        }
    }

    fn end_line(&mut self) {
        if self.mid_line {
            println!();
            self.mid_line = false;
        }
    }

    fn event(&mut self, event: Event) {
        match event {
            Event::Text(piece) => {
                let first = !self.out.started();
                let Some(text) = self.out.push(&piece) else {
                    return;
                };
                self.stop_spinner();
                if first {
                    print!("{}", self.style.prompt("nerva> "));
                }
                print!("{text}");
                self.mid_line = true;
                // A failed flush only delays the text; it shows with the
                // next one or the newline after the reply.
                let _ = io::stdout().flush();
            }
            Event::ToolCall(call) => {
                self.stop_spinner();
                self.end_line();
                println!(
                    "{}{} {}",
                    self.style.prompt("tool> "),
                    call.name,
                    call.arguments
                );
                // The next model reply starts a new block of text.
                self.out = TrimStream::default();
            }
            Event::ToolResult { output, .. } => {
                self.stop_spinner();
                self.print_result(&output);
                self.spinner = Some(Spinner::start("thinking"));
            }
        }
    }

    fn print_result(&self, output: &ToolOutput) {
        let paint = |s: &str| {
            if output.is_error {
                self.style.error_out(s)
            } else {
                self.style.dim(s)
            }
        };
        let (lines, rest) = repl::preview(&output.content, PREVIEW_LINES);
        for line in lines {
            println!("  {}", paint(line));
        }
        if rest > 0 {
            println!("  {}", self.style.dim(&format!("… {rest} more lines")));
        }
    }

    /// Asks whether `call` may run, until the answer is y, n or a. End of
    /// input, or a failed read, declines.
    fn approve(&mut self, call: &ToolCall) -> Approval {
        self.stop_spinner();
        let answer = loop {
            print!(
                "{}",
                self.style
                    .prompt(&format!("allow {}? [y]es / [n]o / [a]lways: ", call.name))
            );
            let _ = io::stdout().flush();
            let mut line = String::new();
            match io::stdin().lock().read_line(&mut line) {
                Ok(0) | Err(_) => {
                    println!();
                    break Approval::Deny;
                }
                Ok(_) => {
                    if let Some(answer) = repl::parse_approval(&line) {
                        break answer;
                    }
                }
            }
        };
        if answer != Approval::Deny {
            self.spinner = Some(Spinner::start("running"));
        }
        answer
    }

    /// Clears the spinner and ends the last line once the turn is over.
    fn finish(mut self) {
        self.stop_spinner();
        self.end_line();
    }
}

/// The line after a turn: token counts, time, and why it ended if that was
/// not a plain answer.
fn print_footer(style: &Style, end: &TurnEnd, took: Duration, args: &Args) {
    let mut footer = format!(
        "[in {} / out {} tokens, {:.1}s]",
        end.usage.input_tokens,
        end.usage.output_tokens,
        took.as_secs_f64()
    );
    match end.reason {
        TurnEndReason::Done(StopReason::MaxTokens) => {
            footer.push_str(" reply cut off at --max-tokens");
        }
        TurnEndReason::StepLimit => footer.push_str(&format!(
            " stopped after {} model calls in one turn",
            args.config.max_steps
        )),
        TurnEndReason::Cancelled => footer.push_str(" cancelled"),
        TurnEndReason::Done(_) => {}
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

    /// Red, for an error shown on stdout (a failed tool call).
    fn error_out(&self, s: &str) -> String {
        Self::paint(self.out, "31", s)
    }
}

/// "thinking…" (or another label) with elapsed seconds on stderr until
/// something is printed.
/// Nothing is drawn when stderr is not a terminal.
struct Spinner {
    done: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Spinner {
    fn start(label: &'static str) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let thread = io::stderr().is_terminal().then(|| {
            let done = Arc::clone(&done);
            thread::spawn(move || {
                let started = Instant::now();
                while !done.load(Ordering::Relaxed) {
                    eprint!("\r{label}… {:.0}s ", started.elapsed().as_secs_f64());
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
