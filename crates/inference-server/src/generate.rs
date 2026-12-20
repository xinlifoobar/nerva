//! Runs an IR [`GenerateRequest`] on the engine.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use inference::tool_call::{self, ToolCallFormat};
use inference::{ChatTemplate, Engine, GenerateParams, Model, Sampler, Tokenizer};

use crate::error::GenerateError;
use inference::chat::{
    GenerateRequest, GenerateResponse, Message, Role, StopReason, StreamEvent, ToolSpec, Usage,
};

/// Tokens that end a reply or document, by name. The model's own EOS token
/// is added to these; see [`Generator::new`].
const STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Generates replies with one loaded model, one request at a time.
pub struct Generator {
    /// The engine serves one sequence at a time, so concurrent requests wait
    /// for this lock.
    engine: Mutex<Engine>,
    tokenizer: Arc<Tokenizer>,
    template: ChatTemplate,
    context_len: usize,
    stop_tokens: Vec<u32>,
    /// Seed for the next request's sampler. A counter rather than a clock,
    /// so a fresh server replays the same samples for the same requests.
    next_seed: AtomicU64,
    /// Number of the next tool call's id, `call_N`. Unique for the life of
    /// the process, so a client can match results to calls across turns.
    next_call: AtomicU64,
}

impl Generator {
    /// Creates a generator whose context (prompt plus reply) holds at most
    /// `context_len` tokens, and which writes prompts with `template`.
    ///
    /// Generation stops on the EOS token the model file declares, and on
    /// [`STOP_TOKENS`] looked up in the tokenizer by name, so no ids are
    /// hard-coded and a model whose reply ends with some other token still
    /// stops.
    pub fn new(
        model: Arc<dyn Model>,
        tokenizer: Arc<Tokenizer>,
        template: ChatTemplate,
        context_len: usize,
    ) -> Self {
        // `Option` iterates over its value, so this appends the EOS token
        // when the file declares one. A repeated id is harmless: the engine
        // only tests membership.
        let stop_tokens = STOP_TOKENS
            .iter()
            .filter_map(|t| tokenizer.token_id(t))
            .chain(model.info().eos_token)
            .collect();
        Generator {
            engine: Mutex::new(Engine::new(model, tokenizer.clone(), context_len)),
            tokenizer,
            template,
            context_len,
            stop_tokens,
            next_seed: AtomicU64::new(0),
            next_call: AtomicU64::new(0),
        }
    }

    /// Generates the assistant's reply to `req`. Blocks while another request
    /// is generating and while this one runs, so call it off the async
    /// runtime.
    pub fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, GenerateError> {
        self.generate_prepared(self.prepare(req)?)
    }

    /// Generates the reply `prepared` describes, whole: [`run`](Self::run)
    /// with its events collected. Blocks like [`generate`](Self::generate).
    pub fn generate_prepared(&self, prepared: Prepared) -> Result<GenerateResponse, GenerateError> {
        let mut message = Message::text(Role::Assistant, "");
        let mut end = None;
        self.run(prepared, |event| {
            match event {
                StreamEvent::TextDelta(text) => message.content.push_str(&text),
                StreamEvent::ToolCall(call) => message.tool_calls.push(call),
                StreamEvent::Stop { reason, usage } => end = Some((reason, usage)),
            }
            ControlFlow::Continue(())
        })?;
        // `run` always ends with a `Stop` event unless `emit` breaks, and
        // this `emit` never does.
        let Some((stop_reason, usage)) = end else {
            unreachable!("generation ended without a Stop event");
        };
        Ok(GenerateResponse {
            message,
            stop_reason,
            usage,
        })
    }

    /// Checks `req` against the model and builds everything generation needs,
    /// without touching the engine.
    ///
    /// Kept apart from [`run`](Self::run) so that a streaming response can
    /// still turn a bad request into an HTTP error before its event stream
    /// starts.
    pub fn prepare(&self, req: &GenerateRequest) -> Result<Prepared, GenerateError> {
        self.prepare_with(req, false)
    }

    /// Like [`prepare`](Self::prepare), but `req.max_tokens` is only an
    /// upper bound: the reply may use at most what the context has left
    /// after the prompt. For APIs whose token limit is optional, such as
    /// Chat Completions, where leaving it out means "up to the context
    /// length". Fails only if the prompt leaves no room at all.
    pub fn prepare_to_fit(&self, req: &GenerateRequest) -> Result<Prepared, GenerateError> {
        self.prepare_with(req, true)
    }

    fn prepare_with(&self, req: &GenerateRequest, fit: bool) -> Result<Prepared, GenerateError> {
        // Calls are only looked for when the request offers tools, so a
        // request without them is generated exactly as before tools existed.
        let tool_format = if req.tools.is_empty() {
            None
        } else {
            Some(
                self.template
                    .tool_call_format()
                    .ok_or(GenerateError::ToolsUnsupported)?,
            )
        };
        let prompt = self
            .template
            .render(&req.messages, &req.tools)
            .map_err(GenerateError::Template)?;
        // The engine encodes the prompt again; checking here first turns an
        // oversized request into a clear client error before any compute.
        let prompt_tokens = self.tokenizer.encode(&prompt)?.len();
        let room = self.context_len.saturating_sub(prompt_tokens);
        let max_tokens = if fit {
            (req.max_tokens as usize).min(room)
        } else {
            req.max_tokens as usize
        };
        // `max_tokens` is 0 only when fitting found no room: a reply needs
        // at least one token.
        if max_tokens == 0 || max_tokens > room {
            return Err(GenerateError::ContextTooLong {
                prompt_tokens,
                max_tokens: count(max_tokens.max(1)),
                context_len: self.context_len,
            });
        }

        let seed = self.next_seed.fetch_add(1, Ordering::Relaxed);
        let sampler = Sampler::new(req.sampling.temperature, req.sampling.top_p, seed)?;
        Ok(Prepared {
            prompt,
            prompt_tokens,
            params: GenerateParams {
                max_tokens,
                stop_tokens: self.stop_tokens.clone(),
            },
            sampler,
            stop: req.stop.clone(),
            tools: req.tools.clone(),
            tool_format,
        })
    }

    /// Generates the reply `prepared` describes, passing it to `emit` as
    /// [`StreamEvent::TextDelta`]s, then any [`StreamEvent::ToolCall`]s, then
    /// a final [`StreamEvent::Stop`].
    ///
    /// Text that could be the start of a stop sequence, or of a tool call
    /// when the request has tools, is held back until it is known not to
    /// be, so neither is ever streamed as text (see [`Reply`]). If `emit`
    /// returns [`ControlFlow::Break`], for example because the client went
    /// away, generation is cancelled and no `Stop` is sent. Blocks like
    /// [`generate`](Self::generate).
    pub fn run(
        &self,
        prepared: Prepared,
        mut emit: impl FnMut(StreamEvent) -> ControlFlow<()>,
    ) -> Result<(), GenerateError> {
        let Prepared {
            prompt,
            params,
            mut sampler,
            stop,
            tools,
            tool_format,
            ..
        } = prepared;
        let mut reply = Reply::new(&stop, tool_format.map(|f| (f, tools.as_slice())));
        let mut cancelled = false;
        // A panic in an earlier request poisons the lock, but the engine
        // starts every generation from an empty cache, so its state is
        // still usable.
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let out = engine.generate(&prompt, &params, &mut sampler, |piece| {
            let (delta, flow) = reply.push(piece);
            if let Some(delta) = delta
                && emit(StreamEvent::TextDelta(delta)).is_break()
            {
                cancelled = true;
                return ControlFlow::Break(());
            }
            flow
        })?;
        drop(engine);
        if cancelled {
            return Ok(());
        }
        let usage = Usage {
            input_tokens: count(out.prompt_tokens),
            output_tokens: count(out.tokens.len()),
        };
        let next_id = || {
            let n = self.next_call.fetch_add(1, Ordering::Relaxed);
            format!("call_{n}")
        };
        // The stream ends after the last event either way, so a Break only
        // skips the events after it.
        for event in reply.finish(out.stop, usage, next_id) {
            if emit(event).is_break() {
                break;
            }
        }
        Ok(())
    }
}

/// The text of a reply as it is generated: what may be streamed yet, and,
/// once generation ends, the events that finish it.
///
/// Text is held back while it could still be the start of a stop sequence,
/// so no part of one is ever emitted. With tools, the same goes for the
/// start of a call ([`tool_call::START`]) and for trailing whitespace: once
/// a call starts, nothing more is streamed, since the rest is the tool-call
/// section, and the text before it ends without trailing whitespace, so the
/// streamed text is the reply's content either way.
#[derive(Debug)]
struct Reply<'a> {
    stops: &'a [String],
    /// How calls are written and the tools they may call, if the request
    /// has tools.
    tools: Option<(ToolCallFormat, &'a [ToolSpec])>,
    /// [`tool_call::START`], as the one "stop sequence" to look for and hold
    /// back, when there are tools; empty otherwise.
    start: Vec<String>,
    text: String,
    /// `text[..sent]` has been emitted.
    sent: usize,
    /// Where the first of `stops` matched, and which.
    matched: Option<(usize, &'a str)>,
    /// Where the tool-call section starts.
    section: Option<usize>,
}

impl<'a> Reply<'a> {
    fn new(stops: &'a [String], tools: Option<(ToolCallFormat, &'a [ToolSpec])>) -> Self {
        Reply {
            stops,
            tools,
            start: tools
                .map(|_| vec![tool_call::START.to_string()])
                .unwrap_or_default(),
            text: String::new(),
            sent: 0,
            matched: None,
            section: None,
        }
    }

    /// Adds a generated piece. Returns the text that can be emitted now, and
    /// whether generation should go on: it stops at a stop sequence.
    fn push(&mut self, piece: &str) -> (Option<String>, ControlFlow<()>) {
        let searched = self.text.len();
        self.text.push_str(piece);
        self.matched = find_stop(&self.text, searched, self.stops);
        if self.section.is_none() {
            self.section = find_stop(&self.text, searched, &self.start).map(|(at, _)| at);
        }
        let limit = match (self.matched, self.section) {
            // The earlier of the two ends what can be streamed.
            (Some((at, _)), Some(section)) if section < at => self.before_section(section),
            (Some((at, _)), _) => at,
            (None, Some(section)) => self.before_section(section),
            (None, None) => {
                let limit =
                    emit_limit(&self.text, self.stops).min(emit_limit(&self.text, &self.start));
                // Whitespace before what is held back is held too: if a call
                // follows, it is not part of the content.
                if self.tools.is_some() {
                    self.text[..limit].trim_end().len()
                } else {
                    limit
                }
            }
        };
        let delta = (limit > self.sent).then(|| {
            let delta = self.text[self.sent..limit].to_string();
            self.sent = limit;
            delta
        });
        let flow = if self.matched.is_some() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        };
        (delta, flow)
    }

    /// The end of the content when the tool-call section starts at
    /// `section`: the text before it, without trailing whitespace.
    fn before_section(&self, section: usize) -> usize {
        self.text[..section].trim_end().len()
    }

    /// The events that finish the reply, given why the engine stopped:
    /// the text held back, then the tool calls and `Stop`.
    ///
    /// Calls are returned only if generation ended at an end-of-turn token
    /// and the whole section parses. Otherwise the section is text, and the
    /// reply ends with the reason generation did: a reply cut off mid-turn
    /// may have been about to change its plan, so its calls are not final.
    fn finish(
        self,
        engine_stop: inference::StopReason,
        usage: Usage,
        next_id: impl FnMut() -> String,
    ) -> Vec<StreamEvent> {
        // A stop sequence can also match in the text flushed after the
        // engine stopped for another reason; the text is cut either way.
        let (end, reason) = match self.matched {
            Some((at, stop)) => (at, StopReason::StopSequence(stop.to_string())),
            None => (
                self.text.len(),
                match engine_stop {
                    inference::StopReason::StopToken(_) => StopReason::EndTurn,
                    // The context check in `prepare` leaves room for
                    // max_tokens, so a full context only happens at
                    // max_tokens too.
                    inference::StopReason::MaxTokens | inference::StopReason::ContextFull => {
                        StopReason::MaxTokens
                    }
                    // The callback breaks only on a stop-sequence match,
                    // handled above, or on cancellation, which returned.
                    inference::StopReason::Cancelled => StopReason::EndTurn,
                },
            ),
        };
        let calls = match (self.tools, self.section) {
            (Some((format, tools)), Some(section))
                if section < end && reason == StopReason::EndTurn =>
            {
                format
                    .parse(&self.text[section..end], tools, next_id)
                    .map(|calls| (section, calls))
            }
            _ => None,
        };
        let mut events = Vec::new();
        let (end, reason) = match calls {
            Some((section, calls)) => {
                let end = self.before_section(section);
                if end > self.sent {
                    events.push(StreamEvent::TextDelta(
                        self.text[self.sent..end].to_string(),
                    ));
                }
                events.extend(calls.into_iter().map(StreamEvent::ToolCall));
                (None, StopReason::ToolUse)
            }
            None => (Some(end), reason),
        };
        if let Some(end) = end
            && end > self.sent
        {
            events.push(StreamEvent::TextDelta(
                self.text[self.sent..end].to_string(),
            ));
        }
        events.push(StreamEvent::Stop { reason, usage });
        events
    }
}

/// A request checked by [`Generator::prepare`], ready for
/// [`Generator::run`].
#[derive(Debug)]
pub struct Prepared {
    prompt: String,
    prompt_tokens: usize,
    params: GenerateParams,
    sampler: Sampler,
    stop: Vec<String>,
    tools: Vec<ToolSpec>,
    /// `Some` only when there are `tools`.
    tool_format: Option<ToolCallFormat>,
}

impl Prepared {
    /// Tokens in the rendered prompt: the reply's `input_tokens`.
    pub fn prompt_tokens(&self) -> u32 {
        count(self.prompt_tokens)
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// How much of `text` can be emitted: all of it, except the longest suffix
/// that is the start of one of `stops` and could still grow into a match.
fn emit_limit(text: &str, stops: &[String]) -> usize {
    let longest = stops.iter().map(String::len).max().unwrap_or(0);
    // Only a proper prefix can still grow; a whole stop sequence would
    // already have matched.
    let max_suffix = longest.saturating_sub(1).min(text.len());
    (1..=max_suffix)
        .rev()
        .map(|k| text.len() - k)
        .filter(|&at| text.is_char_boundary(at))
        .find(|&at| stops.iter().any(|s| s.starts_with(&text[at..])))
        .unwrap_or(text.len())
}

/// The earliest match of any of `stops` in `text`, as its byte offset and
/// the stop sequence.
///
/// `text[..searched]` was already searched, so only matches that end after
/// it are looked for. That keeps each call proportional to the new text, not
/// the whole reply.
fn find_stop<'a>(text: &str, searched: usize, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let longest = stops.iter().map(String::len).max()?;
    let mut start = searched.saturating_sub(longest.saturating_sub(1));
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    stops
        .iter()
        .filter_map(|s| {
            text[start..]
                .find(s.as_str())
                .map(|i| (start + i, s.as_str()))
        })
        .min_by_key(|&(at, _)| at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stops(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_stops_never_match() {
        assert_eq!(find_stop("anything", 0, &[]), None);
    }

    #[test]
    fn earliest_match_wins() {
        let s = stops(&["world", "lo"]);
        assert_eq!(find_stop("hello world", 0, &s), Some((3, "lo")));
    }

    #[test]
    fn match_spanning_pieces_is_found() {
        // "hel" was searched before "lo w" arrived; "lo" straddles them.
        let s = stops(&["lo"]);
        assert_eq!(find_stop("hello w", 3, &s), Some((3, "lo")));
    }

    #[test]
    fn already_searched_text_is_skipped() {
        let s = stops(&["a"]);
        assert_eq!(find_stop("a bc", 2, &s), None);
    }

    #[test]
    fn emit_limit_holds_back_only_possible_stop_starts() {
        assert_eq!(emit_limit("hello", &[]), 5);
        let s = stops(&["END", "\n\n"]);
        assert_eq!(emit_limit("hello", &s), 5);
        assert_eq!(emit_limit("helloE", &s), 5);
        assert_eq!(emit_limit("helloEN", &s), 5);
        assert_eq!(emit_limit("helloNE", &s), 6);
        assert_eq!(emit_limit("helloEX", &s), 7);
        assert_eq!(emit_limit("hi\n", &s), 2);
        assert_eq!(emit_limit("", &s), 0);
    }

    #[test]
    fn emit_limit_respects_char_boundaries() {
        // "éa" starts with the two bytes of `é`; text ending in `é` holds
        // it back whole, never half of it.
        let s = stops(&["éa"]);
        assert_eq!(emit_limit("xé", &s), 1);
        assert_eq!(emit_limit("xéb", &s), 4);
    }

    use inference::chat::ToolCall;

    const USAGE: Usage = Usage {
        input_tokens: 10,
        output_tokens: 5,
    };
    const END_TURN: inference::StopReason = inference::StopReason::StopToken(0);

    fn tools() -> Vec<ToolSpec> {
        vec![ToolSpec {
            name: "run_command".into(),
            description: String::new(),
            parameters: r#"{"type":"object","properties":{"command":{"type":"string"}}}"#.into(),
        }]
    }

    const CALL: &str = "<tool_call>\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>";

    fn ls(id: &str) -> StreamEvent {
        StreamEvent::ToolCall(ToolCall {
            id: id.into(),
            name: "run_command".into(),
            arguments: r#"{"command":"ls"}"#.into(),
        })
    }

    fn text(t: &str) -> StreamEvent {
        StreamEvent::TextDelta(t.into())
    }

    fn stop(reason: StopReason) -> StreamEvent {
        StreamEvent::Stop {
            reason,
            usage: USAGE,
        }
    }

    /// Feeds `pieces` to a [`Reply`] until it asks to stop, then finishes
    /// it with `engine_stop`. Returns every event, the deltas each piece
    /// released (as separate events, unmerged), and how many pieces it took.
    fn run(
        pieces: &[&str],
        stops: &[&str],
        tools: Option<&[ToolSpec]>,
        engine_stop: inference::StopReason,
    ) -> (Vec<StreamEvent>, usize) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut reply = Reply::new(&stops, tools.map(|t| (ToolCallFormat::JsonInTags, t)));
        let mut events = Vec::new();
        let mut used = 0;
        for piece in pieces {
            used += 1;
            let (delta, flow) = reply.push(piece);
            events.extend(delta.map(StreamEvent::TextDelta));
            if flow.is_break() {
                break;
            }
        }
        let mut n = 6;
        events.extend(reply.finish(engine_stop, USAGE, || {
            n += 1;
            format!("call_{n}")
        }));
        (events, used)
    }

    /// All the text deltas joined.
    fn joined(events: &[StreamEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::TextDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn without_tools_text_streams_as_before() {
        // Trailing whitespace and `<tool_call>` are ordinary text.
        let pieces = ["Hi ", "<tool_", "call> x", " \n"];
        let (events, _) = run(&pieces, &[], None, END_TURN);
        assert_eq!(
            events,
            [
                text("Hi "),
                text("<tool_"),
                text("call> x"),
                text(" \n"),
                stop(StopReason::EndTurn)
            ]
        );
    }

    #[test]
    fn calls_are_parsed_and_never_streamed() {
        // Split so the marker straddles pieces.
        let section = format!("{CALL}\n{CALL}\n");
        let mut pieces = vec!["Let me look.", " \n<tool", "_ca"];
        pieces.extend(
            section.as_bytes()["<tool_ca".len()..]
                .chunks(7)
                .map(|c| std::str::from_utf8(c).unwrap()),
        );
        let tools = tools();
        let (events, _) = run(&pieces, &[], Some(&tools), END_TURN);
        assert_eq!(
            events,
            [
                text("Let me look."),
                ls("call_7"),
                ls("call_8"),
                stop(StopReason::ToolUse)
            ]
        );
    }

    #[test]
    fn a_call_with_no_text_before_it() {
        let tools = tools();
        let (events, _) = run(&["\n", CALL], &[], Some(&tools), END_TURN);
        assert_eq!(events, [ls("call_7"), stop(StopReason::ToolUse)]);
    }

    #[test]
    fn trailing_whitespace_is_held_back_but_not_lost() {
        let tools = tools();
        let (events, _) = run(&["a \n", "b\n"], &[], Some(&tools), END_TURN);
        assert_eq!(
            events,
            [
                text("a"),
                text(" \nb"),
                text("\n"),
                stop(StopReason::EndTurn)
            ]
        );
    }

    #[test]
    fn marker_prefix_that_is_not_a_call_is_released() {
        let tools = tools();
        let (events, _) = run(&["x <tool", "box> y"], &[], Some(&tools), END_TURN);
        assert_eq!(joined(&events), "x <toolbox> y");
        assert_eq!(events.last(), Some(&stop(StopReason::EndTurn)));
    }

    #[test]
    fn malformed_section_comes_back_as_text() {
        let tools = tools();
        let bad = "Sure.\n<tool_call>\n{\"name\": \"rm\", \"arguments\": {}}\n</tool_call>";
        let (events, _) = run(&[bad], &[], Some(&tools), END_TURN);
        assert_eq!(joined(&events), bad);
        assert_eq!(events.last(), Some(&stop(StopReason::EndTurn)));
    }

    #[test]
    fn complete_calls_cut_off_by_max_tokens_are_text() {
        let tools = tools();
        let (events, _) = run(
            &["Ok.", CALL],
            &[],
            Some(&tools),
            inference::StopReason::MaxTokens,
        );
        assert_eq!(joined(&events), format!("Ok.{CALL}"));
        assert_eq!(events.last(), Some(&stop(StopReason::MaxTokens)));
    }

    #[test]
    fn a_stop_sequence_in_the_section_ends_it_as_text() {
        let tools = tools();
        let (events, used) = run(
            &["Ok.", CALL, "never"],
            &["</tool_call>"],
            Some(&tools),
            END_TURN,
        );
        assert_eq!(used, 2);
        let cut = CALL.strip_suffix("</tool_call>").unwrap();
        assert_eq!(joined(&events), format!("Ok.{cut}"));
        assert_eq!(
            events.last(),
            Some(&stop(StopReason::StopSequence("</tool_call>".into())))
        );
    }

    #[test]
    fn a_stop_sequence_before_the_section_wins() {
        let tools = tools();
        let (events, _) = run(&["Done.\n\n", CALL], &["\n\n"], Some(&tools), END_TURN);
        assert_eq!(
            events,
            [text("Done."), stop(StopReason::StopSequence("\n\n".into()))]
        );
    }

    #[test]
    fn window_start_respects_char_boundaries() {
        // "aéx" was searched; backing up 2 bytes from 4 lands inside `é`
        // (bytes 1..3), so the window must start at 1 instead.
        let s = stops(&["xy", "zzz"]);
        assert_eq!(find_stop("aéxy", 4, &s), Some((3, "xy")));
    }
}
