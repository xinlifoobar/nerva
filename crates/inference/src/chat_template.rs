//! Renders a conversation with the model's own chat template.
//!
//! The prompt format is part of the model, like its tokenizer: models ship
//! it as a Jinja template, written for Hugging Face `transformers`
//! (`tokenizer.chat_template` in GGUF metadata). It is
//! rendered with `minijinja`, set up the way `transformers` sets up Jinja:
//! `trim_blocks` and `lstrip_blocks` on, Python string methods available,
//! loop controls, macros and `tojson`, and a `raise_exception` function.
//! The `transformers`-only `{% generation %}` block tag is accepted too.

use std::fmt;

use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, ErrorKind, Value, context};

use crate::chat::{Message, Role};
use crate::error::{Error, Result};
use crate::tokenizer::Tokenizer;
use crate::weights::ModelSource;

const NAME: &str = "chat";
const METADATA_KEY: &str = "tokenizer.chat_template";

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplate {
    /// Compiles `source`. `bos_token` and `eos_token` are the texts of the
    /// model's special tokens, which some templates write into the prompt.
    pub fn new(
        source: impl Into<String>,
        bos_token: impl Into<String>,
        eos_token: impl Into<String>,
    ) -> Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(template_error)?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<String, _> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template_owned(NAME, without_generation_tags(&source.into()))
            .map_err(template_error)?;
        Ok(ChatTemplate {
            env,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
        })
    }

    /// Uses the template in a model's metadata, or `source` instead if given
    /// (for a model file without one, or to try another format). The BOS and
    /// EOS token ids in the metadata are turned into text with `tokenizer`;
    /// a missing one is passed to the template as an empty string.
    pub fn from_source(
        src: &impl ModelSource,
        tokenizer: &Tokenizer,
        source: Option<&str>,
    ) -> Result<Self> {
        let source = match source {
            Some(s) => s,
            None => src.require::<&str>(METADATA_KEY)?,
        };
        let token = |key: &str| {
            src.require::<u64>(key)
                .ok()
                .and_then(|id| u32::try_from(id).ok())
                .and_then(|id| tokenizer.decode(&[id]).ok())
                .unwrap_or_default()
        };
        Self::new(
            source,
            token("tokenizer.ggml.bos_token_id"),
            token("tokenizer.ggml.eos_token_id"),
        )
    }

    /// Renders `messages` as a prompt that ends where the assistant's reply
    /// begins.
    ///
    /// Thinking is turned off (`enable_thinking=false`, which Qwen3
    /// templates read), so the reply is plain text. If the last message is
    /// from the assistant, it is a prefill: the conversation is rendered
    /// with it and cut right after its text, so generation continues it.
    /// This is what `transformers` does for `continue_final_message`,
    /// including stripping the prefill's surrounding whitespace.
    pub fn render(&self, messages: &[Message]) -> Result<String> {
        let prefill = match messages.last() {
            Some(m) if m.role == Role::Assistant && !m.content.trim().is_empty() => {
                Some(m.content.trim())
            }
            _ => None,
        };
        // An empty prefill adds nothing to continue from, and cutting after
        // empty text would keep the turn's end marker; it is dropped instead.
        let messages = match messages.last() {
            Some(m) if m.role == Role::Assistant && prefill.is_none() => {
                &messages[..messages.len() - 1]
            }
            _ => messages,
        };
        // Templates expect `{"role": ..., "content": ...}` objects.
        let template_messages: Vec<Value> = messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                };
                context! { role => role, content => &m.content }
            })
            .collect();
        let rendered = self
            .env
            .get_template(NAME)
            .and_then(|t| {
                t.render(context! {
                    messages => template_messages,
                    add_generation_prompt => prefill.is_none(),
                    enable_thinking => false,
                    bos_token => &self.bos_token,
                    eos_token => &self.eos_token,
                })
            })
            .map_err(template_error)?;
        match prefill {
            None => Ok(rendered),
            Some(text) => {
                let end = rendered.rfind(text).ok_or_else(|| {
                    Error::ChatTemplate(
                        "the rendered prompt does not contain the assistant prefill".into(),
                    )
                })? + text.len();
                Ok(rendered[..end].to_string())
            }
        }
    }
}

/// Rewrites `{% generation %}` … `{% endgeneration %}` as `{% if true %}` …
/// `{% endif %}`. `transformers` uses the block to mark the assistant's
/// tokens for training masks; it does not change the rendered text, and
/// `minijinja` has no such tag (LFM3's template uses it). Only the keyword
/// is replaced, so the tag's `-`/`+` whitespace control still applies.
fn without_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open) = rest.find("{%") {
        let Some(len) = rest[open..].find("%}") else {
            break;
        };
        let close = open + len + 2;
        let tag = &rest[open..close];
        let keyword =
            tag[2..tag.len() - 2].trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..open]);
        match keyword {
            "generation" => out.push_str(&tag.replacen("generation", "if true", 1)),
            "endgeneration" => out.push_str(&tag.replacen("endgeneration", "endif", 1)),
            _ => out.push_str(tag),
        }
        rest = &rest[close..];
    }
    out.push_str(rest);
    out
}

/// Keeps `minijinja`'s error type out of this crate's API, as its message.
fn template_error(e: minijinja::Error) -> Error {
    // The alternate form includes the template line that failed.
    Error::ChatTemplate(format!("{e:#}"))
}

impl fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("bos_token", &self.bos_token)
            .field("eos_token", &self.eos_token)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::tokenizer::tests::tokenizer;

    /// Qwen3-0.6B's `chat_template`, copied verbatim from its
    /// `tokenizer_config.json` (the same text is in its GGUF metadata).
    const QWEN3: &str = include_str!("../tests/qwen3_chat_template.jinja");

    fn qwen3() -> ChatTemplate {
        ChatTemplate::new(QWEN3, "", "<|im_end|>").unwrap()
    }

    fn msg(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.into(),
        }
    }

    const REPLY: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    #[test]
    fn user_only() {
        assert_eq!(
            qwen3().render(&[msg(Role::User, "Hi")]).unwrap(),
            format!("<|im_start|>user\nHi<|im_end|>\n{REPLY}")
        );
    }

    #[test]
    fn with_system() {
        assert_eq!(
            qwen3()
                .render(&[msg(Role::System, "Be brief."), msg(Role::User, "Hi")])
                .unwrap(),
            format!(
                "<|im_start|>system\nBe brief.<|im_end|>\n\
                 <|im_start|>user\nHi<|im_end|>\n{REPLY}"
            )
        );
    }

    #[test]
    fn multi_turn() {
        assert_eq!(
            qwen3()
                .render(&[
                    msg(Role::User, "Hi"),
                    msg(Role::Assistant, "Hello."),
                    msg(Role::User, "Bye"),
                ])
                .unwrap(),
            format!(
                "<|im_start|>user\nHi<|im_end|>\n\
                 <|im_start|>assistant\nHello.<|im_end|>\n\
                 <|im_start|>user\nBye<|im_end|>\n{REPLY}"
            )
        );
    }

    #[test]
    fn assistant_prefill_is_left_open() {
        assert_eq!(
            qwen3()
                .render(&[msg(Role::User, "Count"), msg(Role::Assistant, "1, 2,")])
                .unwrap(),
            format!("<|im_start|>user\nCount<|im_end|>\n{REPLY}1, 2,")
        );
    }

    #[test]
    fn blank_prefill_is_dropped() {
        let t = qwen3();
        assert_eq!(
            t.render(&[msg(Role::User, "Hi"), msg(Role::Assistant, " ")])
                .unwrap(),
            t.render(&[msg(Role::User, "Hi")]).unwrap()
        );
    }

    /// A template in another family's style, using what Qwen3's does not:
    /// `bos_token`, `raise_exception` and `trim_blocks`.
    const OTHER: &str = "{{ bos_token }}{% for m in messages %}\
        {% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}\
        [{{ m.role | upper }}] {{ m.content }}{{ eos_token }}\n\
        {% endfor %}\
        {% if add_generation_prompt %}[ASSISTANT]{% endif %}";

    #[test]
    fn other_template_style() {
        let t = ChatTemplate::new(OTHER, "<s>", "</s>").unwrap();
        assert_eq!(
            t.render(&[msg(Role::User, "Hi")]).unwrap(),
            "<s>[USER] Hi</s>\n[ASSISTANT]"
        );
        assert_eq!(
            t.render(&[msg(Role::User, "Hi"), msg(Role::Assistant, "Yes")])
                .unwrap(),
            "<s>[USER] Hi</s>\n[ASSISTANT] Yes"
        );
        let e = t.render(&[msg(Role::System, "x")]).unwrap_err();
        assert!(e.to_string().contains("no system"), "{e}");
    }

    #[test]
    fn generation_tags_and_macros() {
        // The shape of LFM3's template: a macro, and the assistant turn
        // wrapped in a whitespace-trimming `generation` block.
        let src = "{%- macro wrap(r) -%}{{- '<|im_start|>' + r + '\n' -}}{%- endmacro -%}\
            {%- for m in messages -%}{{- wrap(m.role) -}}\
            {%- if m.role == 'assistant' -%}\n  {%- generation -%}\n  \
            {{- m.content + '<|im_end|>' -}}\n  {%- endgeneration -%}\n\
            {%- else -%}{{- m.content + '<|im_end|>' -}}{%- endif -%}{%- endfor -%}\
            {%- if add_generation_prompt -%}{{- wrap('assistant') -}}{%- endif -%}";
        let t = ChatTemplate::new(src, "", "").unwrap();
        let msgs = [
            msg(Role::User, "Hi"),
            msg(Role::Assistant, "Hello"),
            msg(Role::User, "Bye"),
        ];
        assert_eq!(
            t.render(&msgs).unwrap(),
            "<|im_start|>user\nHi<|im_end|><|im_start|>assistant\nHello<|im_end|>\
             <|im_start|>user\nBye<|im_end|><|im_start|>assistant\n"
        );
    }

    #[test]
    fn generation_tag_rewrite_keeps_other_tags() {
        assert_eq!(
            without_generation_tags("a{% generation %}b{%- endgeneration +%}{% if x %}{{ y }}"),
            "a{% if true %}b{%- endif +%}{% if x %}{{ y }}"
        );
    }

    #[test]
    fn syntax_errors_fail_at_compile_time() {
        assert!(ChatTemplate::new("{% if %}", "", "").is_err());
    }

    #[test]
    fn missing_template_in_metadata() {
        let gguf = GgufFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qwen3-tiny.gguf"
        ))
        .unwrap();
        let tok = tokenizer();
        let e = ChatTemplate::from_source(&gguf, &tok, None).unwrap_err();
        assert!(e.to_string().contains(METADATA_KEY), "{e}");
        // A given template is used instead; the tiny model has no BOS or
        // EOS ids, so those are empty.
        let t = ChatTemplate::from_source(&gguf, &tok, Some("[{{ bos_token }}{{ eos_token }}]"))
            .unwrap();
        assert_eq!(t.render(&[]).unwrap(), "[]");
    }
}
