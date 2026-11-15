//! Runs an IR [`GenerateRequest`] on the engine.

use std::fmt;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use inference::{Engine, GenerateParams, Model, Sampler, Tokenizer};

use crate::ir::{GenerateRequest, GenerateResponse, StopReason, Usage};
use crate::template::{ChatTemplate, TemplateError};

/// Tokens that end a Qwen3 reply or document.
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

/// Why a request could not be served.
#[derive(Debug)]
pub enum GenerateError {
    /// The prompt plus `max_tokens` does not fit in the context.
    ContextTooLong {
        /// Tokens in the rendered prompt.
        prompt_tokens: usize,
        /// Requested `max_tokens`.
        max_tokens: u32,
        /// The server's context length.
        context_len: usize,
    },
    /// The chat template could not render the conversation, for example
    /// because it raised an exception about the message order.
    Template(TemplateError),
    /// The engine failed.
    Engine(inference::Error),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GenerateError::ContextTooLong {
                prompt_tokens,
                max_tokens,
                context_len,
            } => write!(
                f,
                "prompt is {prompt_tokens} tokens; with max_tokens {max_tokens} \
                 it exceeds the context length of {context_len} tokens"
            ),
            GenerateError::Template(e) => e.fmt(f),
            GenerateError::Engine(e) => write!(f, "inference failed: {e}"),
        }
    }
}

impl std::error::Error for GenerateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GenerateError::Engine(e) => Some(e),
            GenerateError::Template(e) => Some(e),
            GenerateError::ContextTooLong { .. } => None,
        }
    }
}

impl From<inference::Error> for GenerateError {
    fn from(e: inference::Error) -> Self {
        GenerateError::Engine(e)
    }
}

impl From<TemplateError> for GenerateError {
    fn from(e: TemplateError) -> Self {
        GenerateError::Template(e)
    }
}

impl Generator {
    /// Creates a generator whose context (prompt plus reply) holds at most
    /// `context_len` tokens, and which writes prompts with `template`. Stop
    /// tokens are looked up in the tokenizer by name, so no ids are
    /// hard-coded.
    pub fn new(
        model: Arc<Model>,
        tokenizer: Arc<Tokenizer>,
        template: ChatTemplate,
        context_len: usize,
    ) -> Self {
        let stop_tokens = STOP_TOKENS
            .iter()
            .filter_map(|t| tokenizer.token_id(t))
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
        let prompt = self.template.render(&req.messages)?;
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
        let mut sampler = Sampler::new(req.sampling.temperature, req.sampling.top_p, seed)?;
        let params = GenerateParams {
            max_tokens,
            stop_tokens: self.stop_tokens.clone(),
        };

        let mut text = String::new();
        let mut matched: Option<(usize, &str)> = None;
        // A panic in an earlier request poisons the lock, but the engine
        // starts every generation from an empty cache, so its state is
        // still usable.
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let out = engine.generate(&prompt, &params, &mut sampler, |piece| {
            let searched = text.len();
            text.push_str(piece);
            matched = find_stop(&text, searched, &req.stop);
            if matched.is_some() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })?;
        drop(engine);

        // A stop sequence can also match in the text flushed after the
        // engine stopped for another reason; the text is cut either way.
        let stop_reason = match matched {
            Some((at, stop)) => {
                text.truncate(at);
                StopReason::StopSequence(stop.to_string())
            }
            None => match out.stop {
                inference::StopReason::StopToken(_) => StopReason::EndTurn,
                // The context check above leaves room for max_tokens, so a
                // full context only happens at max_tokens too.
                inference::StopReason::MaxTokens | inference::StopReason::ContextFull => {
                    StopReason::MaxTokens
                }
                // Only a stop-sequence match breaks out of the callback.
                inference::StopReason::Cancelled => StopReason::EndTurn,
            },
        };
        Ok(GenerateResponse {
            content: text,
            stop_reason,
            usage: Usage {
                input_tokens: count(out.prompt_tokens),
                output_tokens: count(out.tokens.len()),
            },
        })
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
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
    fn window_start_respects_char_boundaries() {
        // "aéx" was searched; backing up 2 bytes from 4 lands inside `é`
        // (bytes 1..3), so the window must start at 1 instead.
        let s = stops(&["xy", "zzz"]);
        assert_eq!(find_stop("aéxy", 4, &s), Some((3, "xy")));
    }
}
