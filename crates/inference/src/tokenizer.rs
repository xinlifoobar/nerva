//! Text to token ids and back.
//!
//! Wraps the `tokenizers` crate and loads the model's original
//! `tokenizer.json`. GGUF files embed tokenizer data too, but rebuilding a
//! tokenizer from it is error-prone for large vocabularies, so that is later
//! work (see `docs/inference.md`).

use std::path::Path;

use crate::error::{Error, Result};

/// A tokenizer loaded from a Hugging Face `tokenizer.json`.
pub struct Tokenizer(tokenizers::Tokenizer);

impl Tokenizer {
    /// Loads a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Loads a tokenizer from the contents of a `tokenizer.json` file.
    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        tokenizers::Tokenizer::from_bytes(json)
            .map(Tokenizer)
            .map_err(tokenizer_error)
    }

    /// Token ids for `text`.
    ///
    /// No special tokens are added around the text (Qwen3 uses no BOS
    /// token), but special tokens written in the text, such as
    /// `<|im_start|>`, are encoded as their single ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self.0.encode(text, false).map_err(tokenizer_error)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The text for `ids`. Special tokens are kept, so the text shows exactly
    /// what the model produced.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.0.decode(ids, false).map_err(tokenizer_error)
    }

    /// The id of a single token, for example `<|endoftext|>`, if the
    /// vocabulary has it.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    /// Number of tokens, including added special tokens.
    ///
    /// This can be smaller than the model's [`ModelInfo::vocab_size`]: Qwen3's
    /// embedding matrix is padded beyond the tokenizer's vocabulary.
    ///
    /// [`ModelInfo::vocab_size`]: crate::ModelInfo::vocab_size
    pub fn vocab_size(&self) -> usize {
        self.0.get_vocab_size(true)
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish_non_exhaustive()
    }
}

fn tokenizer_error(e: tokenizers::Error) -> Error {
    Error::Tokenizer(e.to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // A byte-level BPE in the format Qwen3's `tokenizer.json` uses, with just
    // enough vocabulary for the test strings. Byte-level BPE maps every byte
    // to a printable character first: a space becomes `Ġ`, and the UTF-8
    // bytes of `ö` (C3 B6) become `Ã` and `¶`.
    const JSON: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 13, "content": "<|endoftext|>", "single_word": false,
         "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
      "post_processor": null,
      "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                  "trim_offsets": true, "use_regex": true},
      "model": {
        "type": "BPE", "dropout": null, "unk_token": null,
        "continuing_subword_prefix": null, "end_of_word_suffix": null,
        "fuse_unk": false, "byte_fallback": false,
        "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                  "Ġ": 7, "Ã": 8, "¶": 9, "he": 10, "ll": 11, "hell": 12},
        "merges": ["h e", "l l", "he ll"]
      }
    }"#;

    pub(crate) fn tokenizer() -> Tokenizer {
        Tokenizer::from_bytes(JSON.as_bytes()).unwrap()
    }

    #[test]
    fn encodes_with_merges() {
        // "hello" -> "hell" + "o"; " world" -> "Ġ" "w" "o" "r" "l" "d".
        assert_eq!(
            tokenizer().encode("hello world").unwrap(),
            [12, 3, 7, 4, 3, 5, 2, 6]
        );
    }

    #[test]
    fn round_trips_multi_byte_text() {
        let t = tokenizer();
        let text = "hello wörld";
        let ids = t.encode(text).unwrap();
        assert!(ids.contains(&8) && ids.contains(&9), "{ids:?}");
        assert_eq!(t.decode(&ids).unwrap(), text);
    }

    #[test]
    fn special_token_is_one_id() {
        let t = tokenizer();
        assert_eq!(t.token_id("<|endoftext|>"), Some(13));
        assert_eq!(t.encode("hello<|endoftext|>").unwrap(), [12, 3, 13]);
        assert_eq!(t.decode(&[12, 3, 13]).unwrap(), "hello<|endoftext|>");
    }

    #[test]
    fn unknown_token_has_no_id() {
        assert_eq!(tokenizer().token_id("<|im_end|>"), None);
    }

    #[test]
    fn counts_added_tokens() {
        assert_eq!(tokenizer().vocab_size(), 14);
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(matches!(
            Tokenizer::from_bytes(b"{ not json"),
            Err(Error::Tokenizer(_))
        ));
    }
}
