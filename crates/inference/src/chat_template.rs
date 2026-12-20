//! Renders a conversation with the model's own chat template.
//!
//! The prompt format is part of the model, like its tokenizer: models ship
//! it as a Jinja template, written for Hugging Face `transformers`
//! (`tokenizer.chat_template` in GGUF metadata). It is
//! rendered with `minijinja`, set up the way `transformers` sets up Jinja:
//! `trim_blocks` and `lstrip_blocks` on, Python string methods available,
//! loop controls, macros and `tojson`, and a `raise_exception` function.
//! The `transformers`-only `{% generation %}` block tag is accepted too.
//! `tojson` is replaced by one that writes what Python's `json.dumps` does,
//! the filter `transformers` installs: minijinja's escapes `<`, `>`, `&` and
//! `'` for HTML, which would change tool schemas in the prompt.

use std::fmt;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind, Value, context};

use crate::chat::{Message, Role, ToolSpec};
use crate::error::{Error, Result};
use crate::tokenizer::Tokenizer;
use crate::tool_call::ToolCallFormat;
use crate::weights::ModelSource;

const NAME: &str = "chat";
const METADATA_KEY: &str = "tokenizer.chat_template";

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
    tool_call_format: Option<ToolCallFormat>,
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
        env.add_filter("tojson", tojson);
        let source = source.into();
        let tool_call_format = ToolCallFormat::detect(&source);
        env.add_template_owned(NAME, without_generation_tags(&source))
            .map_err(template_error)?;
        Ok(ChatTemplate {
            env,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
            tool_call_format,
        })
    }

    /// How the model this template is for writes tool calls, or `None` if
    /// the template does not teach a known format, in which case the model
    /// cannot be given tools.
    pub fn tool_call_format(&self) -> Option<ToolCallFormat> {
        self.tool_call_format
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
    /// begins, offering the model `tools`.
    ///
    /// Messages and tools are given to the template in the shape
    /// `transformers`' `apply_chat_template(messages, tools=...)` takes:
    /// OpenAI-style function tools, and `tool_calls` and `tool_call_id` on a
    /// message only when it has them. Schemas and call arguments are parsed
    /// from their JSON text into mappings, since templates read their fields
    /// (LFM3's refuses arguments given as a string). With no tools, the
    /// template gets no `tools` variable, so the prompt is what it was before
    /// tools existed.
    ///
    /// Thinking is turned off (`enable_thinking=false`, which Qwen3
    /// templates read), so the reply is plain text. If the last message is
    /// from the assistant, it is a prefill: the conversation is rendered
    /// with it and cut right after its text, so generation continues it.
    /// This is what `transformers` does for `continue_final_message`,
    /// including stripping the prefill's surrounding whitespace. A last
    /// assistant message with tool calls is an error: its calls need their
    /// results before the model can go on, and a prefill cut would drop them.
    pub fn render(&self, messages: &[Message], tools: &[ToolSpec]) -> Result<String> {
        if messages
            .last()
            .is_some_and(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
        {
            return Err(Error::ChatTemplate(
                "the last message is an assistant message with tool calls, \
                 which need their results after it"
                    .into(),
            ));
        }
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
        let template_messages = messages
            .iter()
            .map(template_message)
            .collect::<Result<Vec<_>>>()?;
        let template_tools = tools
            .iter()
            .map(template_tool)
            .collect::<Result<Vec<_>>>()?;
        let ctx = context! {
            messages => template_messages,
            add_generation_prompt => prefill.is_none(),
            enable_thinking => false,
            bos_token => &self.bos_token,
            eos_token => &self.eos_token,
        };
        // Left undefined rather than empty when there are none, as
        // `transformers` does: a template may test `tools is defined`.
        let ctx = if template_tools.is_empty() {
            ctx
        } else {
            context! { tools => template_tools, ..ctx }
        };
        let rendered = self
            .env
            .get_template(NAME)
            .and_then(|t| t.render(ctx))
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

/// A message as templates take it: `{"role", "content"}`, plus
/// `tool_calls` (`[{"id", "type": "function", "function": {"name",
/// "arguments"}}]`) and `tool_call_id` when it has them.
fn template_message(m: &Message) -> Result<Value> {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut message = serde_json::json!({ "role": role, "content": m.content });
    if !m.tool_calls.is_empty() {
        let calls = m
            .tool_calls
            .iter()
            .map(|c| {
                let arguments =
                    parse_json(&c.arguments, || format!("arguments of call `{}`", c.id))?;
                Ok(serde_json::json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": arguments },
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        message["tool_calls"] = calls.into();
    }
    if let Some(id) = &m.tool_call_id {
        message["tool_call_id"] = id.as_str().into();
    }
    Ok(Value::from(Serde(&message)))
}

/// `{"type": "function", "function": {"name", "description", "parameters"}}`.
fn template_tool(t: &ToolSpec) -> Result<Value> {
    let parameters = parse_json(&t.parameters, || format!("parameters of tool `{}`", t.name))?;
    Ok(Value::from(Serde(&serde_json::json!({
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": parameters,
        },
    }))))
}

/// Parses JSON text, keeping the order of object keys.
fn parse_json(text: &str, what: impl FnOnce() -> String) -> Result<serde_json::Value> {
    serde_json::from_str(text)
        .map_err(|e| Error::ChatTemplate(format!("{} is not valid JSON: {e}", what())))
}

/// `tojson` as `transformers` defines it, `json.dumps(value, ensure_ascii=False)`
/// with optional `indent`: minijinja's own filter, without its HTML escapes.
///
/// minijinja writes the same separators and number format as Python, and
/// keeps non-ASCII text as it is; it only adds `\u003c`, `\u003e`,
/// `\u0026` and `\u0027` for `<`, `>`, `&` and `'`, which are undone here.
fn tojson(
    value: &Value,
    indent: Option<Value>,
    kwargs: Kwargs,
) -> std::result::Result<Value, minijinja::Error> {
    let json = minijinja::filters::tojson(value, indent, kwargs)?;
    Ok(Value::from_safe_string(without_html_escapes(
        &json.to_string(),
    )))
}

/// Undoes the four escapes minijinja's `tojson` adds for HTML. Every `\` in
/// JSON output starts an escape, so escapes are walked whole: the text
/// `\\u003c` (an escaped backslash, then `u003c`) is left alone.
fn without_html_escapes(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut rest = json;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        let escape = &rest[at..];
        let plain = match escape.get(..6) {
            Some("\\u003c") => Some('<'),
            Some("\\u003e") => Some('>'),
            Some("\\u0026") => Some('&'),
            Some("\\u0027") => Some('\''),
            _ => None,
        };
        match plain {
            Some(c) => {
                out.push(c);
                rest = &escape[6..];
            }
            None => {
                // `\` plus the escaped character (all of a `\uXXXX` other
                // than the four above is plain hex digits), copied as is.
                let len = escape[1..].chars().next().map_or(1, |c| 1 + c.len_utf8());
                out.push_str(&escape[..len]);
                rest = &escape[len..];
            }
        }
    }
    out.push_str(rest);
    out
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
            .field("tool_call_format", &self.tool_call_format)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ToolCall;
    use crate::gguf::GgufFile;
    use crate::tokenizer::tests::tokenizer;

    /// Qwen3-0.6B's `chat_template`, copied verbatim from its
    /// `tokenizer_config.json` (the same text is in its GGUF metadata).
    const QWEN3: &str = include_str!("../tests/qwen3_chat_template.jinja");

    fn qwen3() -> ChatTemplate {
        ChatTemplate::new(QWEN3, "", "<|im_end|>").unwrap()
    }

    fn msg(role: Role, content: &str) -> Message {
        Message::text(role, content)
    }

    const REPLY: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    #[test]
    fn user_only() {
        assert_eq!(
            qwen3().render(&[msg(Role::User, "Hi")], &[]).unwrap(),
            format!("<|im_start|>user\nHi<|im_end|>\n{REPLY}")
        );
    }

    #[test]
    fn with_system() {
        assert_eq!(
            qwen3()
                .render(
                    &[msg(Role::System, "Be brief."), msg(Role::User, "Hi")],
                    &[]
                )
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
                .render(
                    &[
                        msg(Role::User, "Hi"),
                        msg(Role::Assistant, "Hello."),
                        msg(Role::User, "Bye"),
                    ],
                    &[]
                )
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
                .render(
                    &[msg(Role::User, "Count"), msg(Role::Assistant, "1, 2,")],
                    &[]
                )
                .unwrap(),
            format!("<|im_start|>user\nCount<|im_end|>\n{REPLY}1, 2,")
        );
    }

    #[test]
    fn blank_prefill_is_dropped() {
        let t = qwen3();
        assert_eq!(
            t.render(&[msg(Role::User, "Hi"), msg(Role::Assistant, " ")], &[])
                .unwrap(),
            t.render(&[msg(Role::User, "Hi")], &[]).unwrap()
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
            t.render(&[msg(Role::User, "Hi")], &[]).unwrap(),
            "<s>[USER] Hi</s>\n[ASSISTANT]"
        );
        assert_eq!(
            t.render(&[msg(Role::User, "Hi"), msg(Role::Assistant, "Yes")], &[])
                .unwrap(),
            "<s>[USER] Hi</s>\n[ASSISTANT] Yes"
        );
        let e = t.render(&[msg(Role::System, "x")], &[]).unwrap_err();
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
            t.render(&msgs, &[]).unwrap(),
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
        assert_eq!(t.render(&[], &[]).unwrap(), "[]");
    }

    /// Fixtures written by `scripts/inference/chat_template_fixtures.py`:
    /// conversations in the IR's shape and the prompts `transformers`
    /// renders for them with each model's template.
    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat_templates");

    fn fixture(path: &str) -> String {
        std::fs::read_to_string(format!("{FIXTURES}/{path}")).unwrap()
    }

    fn json_text(v: &serde_json::Value) -> String {
        serde_json::to_string(v).unwrap()
    }

    /// `cases.json` as (name, messages, tools).
    fn cases() -> Vec<(String, Vec<Message>, Vec<ToolSpec>)> {
        let cases: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&fixture("cases.json")).unwrap();
        cases
            .into_iter()
            .map(|(name, case)| {
                let tools = case["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| ToolSpec {
                        name: t["name"].as_str().unwrap().into(),
                        description: t["description"].as_str().unwrap().into(),
                        parameters: json_text(&t["parameters"]),
                    })
                    .collect();
                let messages = case["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| {
                        let role = match m["role"].as_str().unwrap() {
                            "system" => Role::System,
                            "user" => Role::User,
                            "assistant" => Role::Assistant,
                            "tool" => Role::Tool,
                            r => panic!("role {r}"),
                        };
                        let mut msg = Message::text(role, m["content"].as_str().unwrap());
                        if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_array()) {
                            msg.tool_calls = calls
                                .iter()
                                .map(|c| ToolCall {
                                    id: c["id"].as_str().unwrap().into(),
                                    name: c["name"].as_str().unwrap().into(),
                                    arguments: json_text(&c["arguments"]),
                                })
                                .collect();
                        }
                        msg.tool_call_id = m
                            .get("tool_call_id")
                            .and_then(|id| id.as_str())
                            .map(Into::into);
                        msg
                    })
                    .collect();
                (name, messages, tools)
            })
            .collect()
    }

    #[track_caller]
    fn matches_transformers(model: &str) {
        let special: serde_json::Value =
            serde_json::from_str(&fixture(&format!("{model}/special_tokens.json"))).unwrap();
        let t = ChatTemplate::new(
            fixture(&format!("{model}/template.jinja")),
            special["bos"].as_str().unwrap(),
            special["eos"].as_str().unwrap(),
        )
        .unwrap();
        let cases = cases();
        assert!(cases.len() >= 6);
        for (name, messages, tools) in cases {
            let expected = fixture(&format!("{model}/{name}.txt"));
            let got = t.render(&messages, &tools).unwrap();
            assert_eq!(got, expected, "{model}/{name}");
        }
    }

    #[test]
    fn qwen3_matches_transformers() {
        matches_transformers("qwen3");
    }

    #[test]
    fn lfm3_matches_transformers() {
        matches_transformers("lfm3");
    }

    #[test]
    fn tool_call_format_comes_from_the_source() {
        assert_eq!(qwen3().tool_call_format(), Some(ToolCallFormat::JsonInTags));
        let t = ChatTemplate::new(OTHER, "", "").unwrap();
        assert_eq!(t.tool_call_format(), None);
    }

    #[test]
    fn bad_tool_json_is_an_error() {
        let tool = ToolSpec {
            name: "t".into(),
            description: String::new(),
            parameters: "{".into(),
        };
        let e = qwen3()
            .render(&[msg(Role::User, "Hi")], &[tool])
            .unwrap_err();
        assert!(e.to_string().contains("parameters of tool `t`"), "{e}");
    }

    #[test]
    fn last_assistant_message_with_calls_is_an_error() {
        let call = ToolCall {
            id: "c1".into(),
            name: "run_command".into(),
            arguments: "{}".into(),
        };
        for content in ["", "Let me check."] {
            let mut m = msg(Role::Assistant, content);
            m.tool_calls = vec![call.clone()];
            let e = qwen3()
                .render(&[msg(Role::User, "Hi"), m], &[])
                .unwrap_err();
            assert!(e.to_string().contains("tool calls"), "{e}");
        }
    }

    #[test]
    fn html_escapes_are_undone_whole() {
        assert_eq!(
            without_html_escapes(r#""\u003ca\u0026b\u0027\u003e""#),
            r#""<a&b'>""#
        );
        // An escaped backslash before `u003c` is not an escape of `<`.
        assert_eq!(without_html_escapes(r#""\\u003c""#), r#""\\u003c""#);
        assert_eq!(without_html_escapes(r#""\n\u0001\"é""#), r#""\n\u0001\"é""#);
    }

    #[test]
    fn tojson_matches_python() {
        let t = ChatTemplate::new("{{ x | tojson }}|{{ x | tojson(indent=2) }}", "", "").unwrap();
        let env_render = |x: Value| {
            t.env
                .get_template(NAME)
                .unwrap()
                .render(context! { x => x })
                .unwrap()
        };
        let x: serde_json::Value = serde_json::from_str(r#"{"b": "<'&>", "a": [1, 2.5]}"#).unwrap();
        let x = Value::from(Serde(&x));
        assert_eq!(
            env_render(x),
            "{\"b\": \"<'&>\", \"a\": [1, 2.5]}|{\n  \"b\": \"<'&>\",\n  \"a\": [\n    1,\n    2.5\n  ]\n}"
        );
    }
}
