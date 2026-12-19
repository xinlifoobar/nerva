//! Reads the tool calls a model writes.
//!
//! How a model writes a call is part of its prompt format, like its chat
//! template, so it lives here rather than in the server. The format belongs
//! to the template, not the architecture (Qwen3 and Qwen3-Coder share an
//! architecture but write calls differently), so [`ToolCallFormat::detect`]
//! reads it from the template's source.
//!
//! Both formats wrap each call in [`START`] … `</tool_call>`. Everything
//! from the first [`START`] to the end of a reply is its tool-call section;
//! [`ToolCallFormat::parse`] reads that section whole or not at all, so a
//! malformed call never turns into half a plan. See `docs/tool-use.md`.

use serde_json::{Map, Value};

use crate::chat::{ToolCall, ToolSpec};

/// The text that starts every call, and so the tool-call section.
pub const START: &str = "<tool_call>";
const END: &str = "</tool_call>";

/// How a model writes a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallFormat {
    /// One JSON object with `name` and `arguments` (Qwen3, Hermes-style):
    /// `<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>`.
    JsonInTags,
    /// One `<parameter=K>` block per argument (LFM3, Qwen3-Coder):
    /// `<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>`.
    XmlFunction,
}

impl ToolCallFormat {
    /// The format a chat template teaches its model, or `None` if the
    /// template does not render tool calls in a known format.
    pub fn detect(template_source: &str) -> Option<Self> {
        // XML first: Qwen3-Coder's template also mentions `arguments`.
        if template_source.contains("<function=") {
            Some(ToolCallFormat::XmlFunction)
        } else if template_source.contains(START) && template_source.contains("arguments") {
            Some(ToolCallFormat::JsonInTags)
        } else {
            None
        }
    }

    /// Reads the calls in `section`, the text from the first [`START`] to
    /// the end of the reply. Each call gets the next id from `next_id`, and
    /// only once the whole section has parsed, so a failed parse uses none.
    ///
    /// Returns `None` if the section is malformed in any way: a call that
    /// does not parse, names a tool not in `tools`, or whose arguments are
    /// not a JSON object, a missing `</tool_call>`, or anything but
    /// whitespace between and after the calls.
    pub fn parse(
        self,
        section: &str,
        tools: &[ToolSpec],
        mut next_id: impl FnMut() -> String,
    ) -> Option<Vec<ToolCall>> {
        let calls = split(section)?
            .into_iter()
            .map(|body| {
                let (name, arguments) = match self {
                    ToolCallFormat::JsonInTags => parse_json(body)?,
                    ToolCallFormat::XmlFunction => parse_xml(body, tools)?,
                };
                tools
                    .iter()
                    .any(|t| t.name == name)
                    .then_some((name, arguments))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(
            calls
                .into_iter()
                .map(|(name, arguments)| ToolCall {
                    id: next_id(),
                    name,
                    arguments: Value::Object(arguments).to_string(),
                })
                .collect(),
        )
    }
}

/// The bodies of the `<tool_call>` blocks in `section`, which must hold
/// nothing else but whitespace, and at least one block.
fn split(section: &str) -> Option<Vec<&str>> {
    let mut bodies = Vec::new();
    let mut rest = section.trim_start();
    while !rest.is_empty() {
        let body = rest.strip_prefix(START)?;
        let end = body.find(END)?;
        bodies.push(&body[..end]);
        rest = body[end + END.len()..].trim_start();
    }
    (!bodies.is_empty()).then_some(bodies)
}

/// `{"name": ..., "arguments": {...}}`.
fn parse_json(body: &str) -> Option<(String, Map<String, Value>)> {
    let Value::Object(mut call) = serde_json::from_str(body.trim()).ok()? else {
        return None;
    };
    let Some(Value::String(name)) = call.remove("name") else {
        return None;
    };
    let Some(Value::Object(arguments)) = call.remove("arguments") else {
        return None;
    };
    call.is_empty().then_some((name, arguments))
}

/// `<function=NAME>` then `<parameter=K>\nV\n</parameter>` blocks, then
/// `</function>`.
fn parse_xml(body: &str, tools: &[ToolSpec]) -> Option<(String, Map<String, Value>)> {
    let rest = body.trim().strip_prefix("<function=")?;
    let (name, rest) = rest.split_once('>')?;
    let mut rest = rest.strip_suffix("</function>")?;
    let schema = tools
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| serde_json::from_str::<Value>(&t.parameters).ok());
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        // The template writes the value on lines of its own.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let value = xml_value(value, schema.as_ref().and_then(|s| property_type(s, key)));
        if arguments.insert(key.to_string(), value).is_some() {
            return None;
        }
        rest = after;
    }
    Some((name.to_string(), arguments))
}

/// The `type` of property `key` in a JSON Schema.
fn property_type<'a>(schema: &'a Value, key: &str) -> Option<&'a Value> {
    schema.get("properties")?.get(key)?.get("type")
}

/// The value of a `<parameter>` block. Templates write strings as they are
/// and every other value as JSON (LFM3's `render_value`), so a parameter
/// the schema says may be a string (or that has no schema) stays text, and
/// any other is read as JSON, or kept as text if it is not JSON.
fn xml_value(text: &str, schema_type: Option<&Value>) -> Value {
    let may_be_string = match schema_type {
        None => true,
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(types)) => types.iter().any(|t| t == "string"),
        Some(_) => true,
    };
    if may_be_string {
        return Value::String(text.to_string());
    }
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<ToolSpec> {
        let tool = |name: &str, parameters: &str| ToolSpec {
            name: name.into(),
            description: String::new(),
            parameters: parameters.into(),
        };
        vec![
            tool(
                "run_command",
                r#"{"type": "object", "properties": {"command": {"type": "string"}}}"#,
            ),
            tool(
                "read_file",
                r#"{"type": "object", "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "numbered": {"type": "boolean"},
                    "ranges": {"type": "array"},
                    "opts": {"type": "object"},
                    "note": {"type": ["string", "null"]}
                }}"#,
            ),
        ]
    }

    fn ids() -> impl FnMut() -> String {
        let mut n = 0;
        move || {
            n += 1;
            format!("call_{n}")
        }
    }

    fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    fn parse(format: ToolCallFormat, section: &str) -> Option<Vec<ToolCall>> {
        format.parse(section, &tools(), ids())
    }

    #[test]
    fn detects_formats() {
        let fixture = |model| {
            std::fs::read_to_string(format!(
                "{}/tests/fixtures/chat_templates/{model}/template.jinja",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap()
        };
        assert_eq!(
            ToolCallFormat::detect(&fixture("qwen3")),
            Some(ToolCallFormat::JsonInTags)
        );
        assert_eq!(
            ToolCallFormat::detect(&fixture("lfm3")),
            Some(ToolCallFormat::XmlFunction)
        );
        assert_eq!(
            ToolCallFormat::detect("{% for m in messages %}{{ m.content }}{% endfor %}"),
            None
        );
    }

    #[test]
    fn json_calls() {
        let section = "<tool_call>\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>\n\
                       <tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\", \"offset\": 3}}\n</tool_call>\n";
        assert_eq!(
            parse(ToolCallFormat::JsonInTags, section).unwrap(),
            [
                call("call_1", "run_command", r#"{"command":"ls"}"#),
                call("call_2", "read_file", r#"{"path":"a","offset":3}"#),
            ]
        );
    }

    #[test]
    fn json_argument_order_is_kept() {
        let section =
            "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"z\": 1, \"a\": 2}}</tool_call>";
        assert_eq!(
            parse(ToolCallFormat::JsonInTags, section).unwrap()[0].arguments,
            r#"{"z":1,"a":2}"#
        );
    }

    #[test]
    fn xml_calls_with_typed_values() {
        let section = "<tool_call>\n<function=read_file>\n\
                       <parameter=path>\na.txt\n</parameter>\n\
                       <parameter=offset>\n3\n</parameter>\n\
                       <parameter=numbered>\ntrue\n</parameter>\n\
                       <parameter=ranges>\n[1, 2]\n</parameter>\n\
                       <parameter=opts>\n{\"x\": null}\n</parameter>\n\
                       <parameter=note>\n42\n</parameter>\n\
                       <parameter=extra>\n7\n</parameter>\n\
                       </function>\n</tool_call>\n\n\
                       <tool_call>\n<function=run_command>\n\
                       <parameter=command>\necho 'a\nb'\n</parameter>\n\
                       </function>\n</tool_call>";
        assert_eq!(
            parse(ToolCallFormat::XmlFunction, section).unwrap(),
            [
                call(
                    "call_1",
                    "read_file",
                    // A string-typed (or unknown) parameter stays text even
                    // when it looks like JSON.
                    r#"{"path":"a.txt","offset":3,"numbered":true,"ranges":[1,2],"opts":{"x":null},"note":"42","extra":"7"}"#,
                ),
                call("call_2", "run_command", r#"{"command":"echo 'a\nb'"}"#),
            ]
        );
    }

    #[test]
    fn xml_non_json_value_stays_text() {
        let section = "<tool_call>\n<function=read_file>\n<parameter=offset>\nthree\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            parse(ToolCallFormat::XmlFunction, section).unwrap()[0].arguments,
            r#"{"offset":"three"}"#
        );
    }

    #[test]
    fn xml_call_without_parameters() {
        let section = "<tool_call>\n<function=run_command>\n</function>\n</tool_call>";
        assert_eq!(
            parse(ToolCallFormat::XmlFunction, section).unwrap(),
            [call("call_1", "run_command", "{}")]
        );
    }

    #[test]
    fn malformed_sections_are_none() {
        let json = |body: &str| format!("<tool_call>\n{body}\n</tool_call>");
        let ok = json(r#"{"name": "run_command", "arguments": {}}"#);
        for section in [
            String::new(),
            "   ".into(),
            json("{not json"),
            json(r#"{"name": "rm_rf", "arguments": {}}"#),
            json(r#"{"name": "run_command", "arguments": "{}"}"#),
            json(r#"{"name": "run_command"}"#),
            json(r#"{"name": "run_command", "arguments": {}, "extra": 1}"#),
            json(r#"["run_command"]"#),
            // Cut off by max_tokens.
            "<tool_call>\n{\"name\": \"run_command\", \"arguments\": {}}".into(),
            format!("{ok} and then some text"),
            format!("{ok} prose {ok}"),
        ] {
            assert_eq!(
                parse(ToolCallFormat::JsonInTags, &section),
                None,
                "{section:?}"
            );
        }

        let xml = |body: &str| format!("<tool_call>\n{body}\n</tool_call>");
        for section in [
            xml("<function=rm_rf>\n</function>"),
            xml("<function=run_command>\n<parameter=command>\nls\n</function>"),
            xml("<function=run_command>\nstray\n</function>"),
            xml(
                "<function=run_command>\n<parameter=command>\na\n</parameter>\n<parameter=command>\nb\n</parameter>\n</function>",
            ),
            xml("<function=run_command>"),
            xml(r#"{"name": "run_command", "arguments": {}}"#),
        ] {
            assert_eq!(
                parse(ToolCallFormat::XmlFunction, &section),
                None,
                "{section:?}"
            );
        }
    }

    #[test]
    fn failed_parse_uses_no_ids() {
        let mut used = 0;
        let section = "<tool_call>{\"name\": \"run_command\", \"arguments\": {}}</tool_call>\
                       <tool_call>{\"name\": \"rm_rf\", \"arguments\": {}}</tool_call>";
        let got = ToolCallFormat::JsonInTags.parse(section, &tools(), || {
            used += 1;
            String::new()
        });
        assert_eq!(got, None);
        assert_eq!(used, 0);
    }
}
