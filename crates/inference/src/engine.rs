//! Single-sequence text generation with streaming output.

use std::ops::ControlFlow;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::kv_cache::KvCache;
use crate::model::Model;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

/// Runs a [`Model`] on one sequence at a time: encodes a prompt, then samples
/// tokens one by one and streams their text.
///
/// The engine owns the KV cache so its allocation is reused across calls.
/// Each [`generate`](Engine::generate) call starts from an empty cache. Model
/// and tokenizer are shared through [`Arc`], so an engine has no borrowed
/// lifetime and can be kept behind a mutex and moved to a worker thread.
pub struct Engine {
    model: Arc<Model>,
    tokenizer: Arc<Tokenizer>,
    cache: KvCache,
}

/// When to stop generating.
#[derive(Debug, Clone, Default)]
pub struct GenerateParams {
    /// Most tokens to generate, not counting the prompt or a stop token.
    pub max_tokens: usize,
    /// Tokens that end generation, such as `<|im_end|>`. A stop token is not
    /// part of the output.
    pub stop_tokens: Vec<u32>,
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model produced this stop token.
    StopToken(u32),
    /// [`GenerateParams::max_tokens`] tokens were generated.
    MaxTokens,
    /// The KV cache is full.
    ContextFull,
    /// The text callback returned [`ControlFlow::Break`], for example because
    /// a stop sequence matched or the client went away.
    Cancelled,
}

/// The result of [`Engine::generate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    /// Number of tokens the prompt encoded to.
    pub prompt_tokens: usize,
    /// Generated token ids, without the prompt or the stop token.
    pub tokens: Vec<u32>,
    /// Why generation ended.
    pub stop: StopReason,
}

impl Engine {
    /// Creates an engine whose context (prompt plus output) holds at most
    /// `context_len` tokens.
    pub fn new(model: Arc<Model>, tokenizer: Arc<Tokenizer>, context_len: usize) -> Self {
        let cache = KvCache::new(model.config(), context_len);
        Engine {
            model,
            tokenizer,
            cache,
        }
    }

    /// Generates a continuation of `prompt`, calling `on_text` with each new
    /// piece of text as soon as it is complete.
    ///
    /// `on_text` returns [`ControlFlow::Break`] to stop early; generation then
    /// ends with [`StopReason::Cancelled`] and the piece just passed is the
    /// last one. The prompt is used as is: chat templates are the caller's
    /// job. Fails if the prompt is empty or does not fit in the context.
    pub fn generate(
        &mut self,
        prompt: &str,
        params: &GenerateParams,
        sampler: &mut Sampler,
        mut on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Generation> {
        self.cache.clear();
        let prompt = self.tokenizer.encode(prompt)?;
        if prompt.is_empty() {
            return Err(Error::EmptyPrompt);
        }

        let vocab = self.model.config().vocab_size;
        // Qwen3's embedding matrix is padded beyond the tokenizer's
        // vocabulary; padding ids have no text, so they are never sampled.
        let sampled_vocab = self.tokenizer.vocab_size().min(vocab);

        let mut logits = self.model.forward(&prompt, &mut self.cache)?;
        logits.drain(..logits.len() - vocab);

        let mut tokens = Vec::new();
        let mut stream = TextStream::default();
        let stop = if params.max_tokens == 0 {
            StopReason::MaxTokens
        } else {
            loop {
                let token = sampler.sample(&logits[..sampled_vocab]);
                if params.stop_tokens.contains(&token) {
                    break StopReason::StopToken(token);
                }
                tokens.push(token);
                if let Some(text) = stream.push(&self.tokenizer, token)?
                    && on_text(&text).is_break()
                {
                    break StopReason::Cancelled;
                }
                // `tokens` grows by one per step from empty, so it reaches
                // `max_tokens` exactly.
                if tokens.len() == params.max_tokens {
                    break StopReason::MaxTokens;
                }
                if self.cache.len() == self.cache.capacity() {
                    break StopReason::ContextFull;
                }
                logits = self.model.forward(&[token], &mut self.cache)?;
            }
        };
        // A cancelled caller asked for no more text, so held-back bytes are
        // dropped rather than flushed.
        if stop != StopReason::Cancelled
            && let Some(text) = stream.flush(&self.tokenizer)?
        {
            // Generation is over either way, so a Break here changes nothing.
            let _ = on_text(&text);
        }
        Ok(Generation {
            prompt_tokens: prompt.len(),
            tokens,
            stop,
        })
    }
}

/// Turns tokens into text incrementally.
///
/// A character can span several byte-level tokens, and decoding only part of
/// it gives `U+FFFD`. Text is therefore held back until it no longer ends in
/// `U+FFFD`. Only the tokens since the last emitted piece (plus the ones
/// before it, for context) are decoded, so each step costs O(1) tokens.
#[derive(Debug, Default)]
struct TextStream {
    tokens: Vec<u32>,
    /// Start of the decode window.
    prev: usize,
    /// End of the text already emitted.
    current: usize,
}

impl TextStream {
    /// Adds a token; returns the new text, if any is complete.
    fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> Result<Option<String>> {
        let emitted = tokenizer.decode(&self.tokens[self.prev..self.current])?;
        self.tokens.push(token);
        let text = tokenizer.decode(&self.tokens[self.prev..])?;
        if text.len() > emitted.len() && !text.ends_with('\u{FFFD}') {
            let new = text.get(emitted.len()..).unwrap_or(&text).to_string();
            self.prev = self.current;
            self.current = self.tokens.len();
            Ok(Some(new))
        } else {
            Ok(None)
        }
    }

    /// Text still held back, even if it ends in an incomplete character.
    fn flush(&mut self, tokenizer: &Tokenizer) -> Result<Option<String>> {
        let emitted = tokenizer.decode(&self.tokens[self.prev..self.current])?;
        let text = tokenizer.decode(&self.tokens[self.prev..])?;
        self.prev = self.tokens.len();
        self.current = self.tokens.len();
        Ok(text
            .get(emitted.len()..)
            .filter(|s| !s.is_empty())
            .map(str::to_string))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::tests::tokenizer;

    const MODEL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/qwen3-tiny.gguf"
    );
    /// `<|endoftext|>` in the test tokenizer.
    const EOT: u32 = 13;
    /// The test tokenizer has 14 tokens, the tiny model 256: generation must
    /// stay within the first 14.
    const TOKENIZER_VOCAB: usize = 14;

    fn params(max_tokens: usize) -> GenerateParams {
        GenerateParams {
            max_tokens,
            stop_tokens: vec![],
        }
    }

    fn setup(context_len: usize) -> (Engine, Arc<Model>, Arc<Tokenizer>) {
        let model = Arc::new(Model::load(MODEL).unwrap());
        let tok = Arc::new(tokenizer());
        let engine = Engine::new(model.clone(), tok.clone(), context_len);
        (engine, model, tok)
    }

    fn ignore(_: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }

    #[test]
    fn engine_can_move_to_another_thread() {
        fn assert_send<T: Send + 'static>() {}
        assert_send::<Engine>();
    }

    #[test]
    fn greedy_matches_full_recomputation() {
        let (mut engine, model, tok) = setup(64);
        let mut text = String::new();
        let out = engine
            .generate("hello", &params(8), &mut Sampler::greedy(), |t| {
                text.push_str(t);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(out.stop, StopReason::MaxTokens);
        assert_eq!(out.prompt_tokens, tok.encode("hello").unwrap().len());
        assert_eq!(out.tokens.len(), 8);
        assert_eq!(text, tok.decode(&out.tokens).unwrap());

        // Each generated token is the argmax over the tokenizer's vocabulary
        // of a fresh forward pass over everything before it.
        let vocab = model.config().vocab_size;
        let mut seq = tok.encode("hello").unwrap();
        for &t in &out.tokens {
            let mut cache = KvCache::new(model.config(), 64);
            let logits = model.forward(&seq, &mut cache).unwrap();
            let last = &logits[logits.len() - vocab..][..TOKENIZER_VOCAB];
            assert_eq!(Sampler::greedy().sample(last), t);
            seq.push(t);
        }
    }

    #[test]
    fn stops_on_stop_token() {
        let (mut engine, _, _) = setup(64);
        let first = engine
            .generate("hello", &params(1), &mut Sampler::greedy(), ignore)
            .unwrap()
            .tokens[0];

        let p = GenerateParams {
            max_tokens: 8,
            stop_tokens: vec![EOT, first],
        };
        let mut text = String::new();
        let out = engine
            .generate("hello", &p, &mut Sampler::greedy(), |t| {
                text.push_str(t);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(out.stop, StopReason::StopToken(first));
        assert!(out.tokens.is_empty());
        assert!(text.is_empty());
    }

    #[test]
    fn callback_can_cancel() {
        let (mut engine, _, tok) = setup(64);
        let mut pieces = Vec::new();
        let out = engine
            .generate("hello", &params(8), &mut Sampler::greedy(), |t| {
                pieces.push(t.to_string());
                ControlFlow::Break(())
            })
            .unwrap();
        assert_eq!(out.stop, StopReason::Cancelled);
        assert_eq!(pieces.len(), 1, "no text after Break: {pieces:?}");
        assert_eq!(pieces[0], tok.decode(&out.tokens).unwrap());
        assert!(out.tokens.len() < 8);
    }

    #[test]
    fn stops_when_context_is_full() {
        let (_, model, tok) = setup(1);
        let prompt_len = tok.encode("hello").unwrap().len();
        let mut engine = Engine::new(model, tok, prompt_len + 2);
        let out = engine
            .generate("hello", &params(100), &mut Sampler::greedy(), ignore)
            .unwrap();
        assert_eq!(out.stop, StopReason::ContextFull);
        // The last token is sampled from the full cache but never fed back.
        assert_eq!(out.tokens.len(), 3);
    }

    #[test]
    fn zero_max_tokens_generates_nothing() {
        let (mut engine, _, _) = setup(64);
        let out = engine
            .generate("hello", &params(0), &mut Sampler::greedy(), ignore)
            .unwrap();
        assert_eq!(out.stop, StopReason::MaxTokens);
        assert!(out.tokens.is_empty());
    }

    #[test]
    fn rejects_empty_and_oversized_prompts() {
        let (mut engine, _, _) = setup(2);
        let mut s = Sampler::greedy();
        assert!(matches!(
            engine.generate("", &params(4), &mut s, ignore),
            Err(Error::EmptyPrompt)
        ));
        assert!(matches!(
            engine.generate("hello world", &params(4), &mut s, ignore),
            Err(Error::ContextOverflow { .. })
        ));
    }

    #[test]
    fn text_stream_holds_back_partial_characters() {
        let tok = tokenizer();
        let text = "hello wörld";
        let ids = tok.encode(text).unwrap();
        let mut stream = TextStream::default();
        let mut out = String::new();
        for id in ids {
            if let Some(piece) = stream.push(&tok, id).unwrap() {
                assert!(!piece.contains('\u{FFFD}'), "{piece:?}");
                out.push_str(&piece);
            }
        }
        assert_eq!(stream.flush(&tok).unwrap(), None);
        assert_eq!(out, text);
    }

    #[test]
    fn text_stream_flushes_incomplete_character() {
        let tok = tokenizer();
        let mut stream = TextStream::default();
        // 8 is `Ã`, the first byte of `ö`; on its own it is not valid UTF-8.
        assert_eq!(stream.push(&tok, 12).unwrap().as_deref(), Some("hell"));
        assert_eq!(stream.push(&tok, 8).unwrap(), None);
        assert_eq!(stream.flush(&tok).unwrap().as_deref(), Some("\u{FFFD}"));
    }
}
