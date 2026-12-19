//! Runs an IR [`GenerateRequest`] on the engine.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use inference::{ChatTemplate, Engine, GenerateParams, Model, Sampler, Tokenizer};

use crate::error::GenerateError;
use inference::chat::{
    GenerateRequest, GenerateResponse, Message, Role, StopReason, StreamEvent, Usage,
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
        }
    }

    /// Generates the assistant's reply to `req`. Blocks while another request
    /// is generating and while this one runs, so call it off the async
    /// runtime.
    pub fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, GenerateError> {
        let prepared = self.prepare(req)?;
        let mut content = String::new();
        let mut end = None;
        self.run(prepared, |event| {
            match event {
                StreamEvent::TextDelta(text) => content.push_str(&text),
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
            message: Message::text(Role::Assistant, content),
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
        if !req.tools.is_empty() && self.template.tool_call_format().is_none() {
            return Err(GenerateError::ToolsUnsupported);
        }
        let prompt = self
            .template
            .render(&req.messages, &req.tools)
            .map_err(GenerateError::Template)?;
        // The engine encodes the prompt again; checking here first turns an
        // oversized request into a clear client error before any compute.
        let prompt_tokens = self.tokenizer.encode(&prompt)?.len();
        let max_tokens = req.max_tokens as usize;
        if prompt_tokens.saturating_add(max_tokens) > self.context_len {
            return Err(GenerateError::ContextTooLong {
                prompt_tokens,
                max_tokens: req.max_tokens,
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
        })
    }

    /// Generates the reply `prepared` describes, passing it to `emit` as
    /// [`StreamEvent::TextDelta`]s and a final [`StreamEvent::Stop`].
    ///
    /// Text that could be the start of a stop sequence is held back until it
    /// is known not to be, so no part of a stop sequence is ever emitted. If
    /// `emit` returns [`ControlFlow::Break`], for example because the client
    /// went away, generation is cancelled and no `Stop` is sent. Blocks like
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
            ..
        } = prepared;
        let mut text = String::new();
        // `text[..sent]` has been emitted.
        let mut sent = 0;
        let mut matched: Option<(usize, &str)> = None;
        let mut cancelled = false;
        // A panic in an earlier request poisons the lock, but the engine
        // starts every generation from an empty cache, so its state is
        // still usable.
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let out = engine.generate(&prompt, &params, &mut sampler, |piece| {
            let searched = text.len();
            text.push_str(piece);
            matched = find_stop(&text, searched, &stop);
            let limit = match matched {
                Some((at, _)) => at,
                None => emit_limit(&text, &stop),
            };
            if limit > sent {
                let delta = text[sent..limit].to_string();
                sent = limit;
                if emit(StreamEvent::TextDelta(delta)).is_break() {
                    cancelled = true;
                    return ControlFlow::Break(());
                }
            }
            if matched.is_some() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })?;
        drop(engine);
        if cancelled {
            return Ok(());
        }

        // A stop sequence can also match in the text flushed after the
        // engine stopped for another reason; the text is cut either way.
        let (end, reason) = match matched {
            Some((at, stop)) => (at, StopReason::StopSequence(stop.to_string())),
            None => (
                text.len(),
                match out.stop {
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
        // Text held back because it might have started a stop sequence.
        if end > sent && emit(StreamEvent::TextDelta(text[sent..end].to_string())).is_break() {
            return Ok(());
        }
        // The stream is over either way, so a Break here changes nothing.
        let _ = emit(StreamEvent::Stop {
            reason,
            usage: Usage {
                input_tokens: count(out.prompt_tokens),
                output_tokens: count(out.tokens.len()),
            },
        });
        Ok(())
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

    #[test]
    fn window_start_respects_char_boundaries() {
        // "aéx" was searched; backing up 2 bytes from 4 lands inside `é`
        // (bytes 1..3), so the window must start at 1 instead.
        let s = stops(&["xy", "zzz"]);
        assert_eq!(find_stop("aéxy", 4, &s), Some((3, "xy")));
    }
}
