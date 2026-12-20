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
        let types = schema.as_ref().and_then(|s| property_types(s, key));
        let value = xml_value(value, types.as_deref());
        if arguments.insert(key.to_string(), value).is_some() {
            return None;
        }
        rest = after;
    }
    Some((name.to_string(), arguments))
}

/// The JSON types property `key` of a JSON Schema allows, from its `type`
/// (one name or a list) or, failing that, the `type`s of its `anyOf` or
/// `oneOf` branches, the way generated schemas write optional values.
/// `None` if the schema does not constrain it.
fn property_types<'a>(schema: &'a Value, key: &str) -> Option<Vec<&'a str>> {
    types(schema.get("properties")?.get(key)?)
}

fn types(schema: &Value) -> Option<Vec<&str>> {
    match schema.get("type") {
        Some(Value::String(t)) => return Some(vec![t]),
        Some(Value::Array(ts)) => return Some(ts.iter().filter_map(Value::as_str).collect()),
        _ => {}
    }
    let branches = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))?
        .as_array()?;
    // One unconstrained branch leaves the whole property unconstrained.
    let mut all = Vec::new();
    for branch in branches {
        all.extend(types(branch)?);
    }
    Some(all)
}

/// The value of a `<parameter>` block. Templates write strings as they are
/// and every other value as JSON (LFM3's `render_value`), so text the
/// schema allows to be a string (or that has no schema) stays text, except
/// `null` where null is allowed too. Otherwise the text is read as JSON and
/// kept if its type is allowed (an integral number counts as an integer,
/// empty text as an empty object or array); anything else stays text, for
/// the tool to refuse.
fn xml_value(text: &str, types: Option<&[&str]>) -> Value {
    let text_value = || Value::String(text.to_string());
    let Some(types) = types else {
        return text_value();
    };
    let allows = |t: &str| types.contains(&t);
    let trimmed = text.trim();
    if allows("string") {
        return if allows("null") && trimmed == "null" {
            Value::Null
        } else {
            text_value()
        };
    }
    if trimmed.is_empty() {
        return if allows("object") {
            Value::Object(Map::new())
        } else if allows("array") {
            Value::Array(Vec::new())
        } else {
            text_value()
        };
    }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
        return text_value();
    };
    let fits = match &value {
        Value::Null => allows("null"),
        Value::Bool(_) => allows("boolean"),
        Value::Number(_) if allows("number") => true,
        Value::Number(n) if allows("integer") => {
            if n.is_i64() || n.is_u64() {
                true
            } else {
                // `5.0` for an integer: the value, written as a float. Past
                // 2^53 a float is no longer exact, so it stays text.
                match n.as_f64() {
                    Some(f) if f.fract() == 0.0 && f.abs() < 2f64.powi(53) => {
                        return Value::from(f as i64);
                    }
                    _ => false,
                }
            }
        }
        Value::Number(_) => false,
        Value::String(_) => false,
        Value::Array(_) => allows("array"),
        Value::Object(_) => allows("object"),
    };
    if fits { value } else { text_value() }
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
    fn xml_values_follow_the_schema() {
        let tool = ToolSpec {
            name: "f".into(),
            description: String::new(),
            parameters: r#"{"type": "object", "properties": {
                "opt_int": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "one_of": {"oneOf": [{"type": "boolean"}, {"type": "array"}]},
                "open": {"anyOf": [{"type": "integer"}, {}]},
                "int": {"type": "integer"},
                "num": {"type": "number"},
                "obj": {"type": "object"},
                "arr": {"type": "array"},
                "str_or_null": {"type": ["string", "null"]},
                "str": {"type": "string"}
            }}"#
            .into(),
        };
        let value = |key: &str, text: &str| {
            let section = format!(
                "<tool_call>\n<function=f>\n<parameter={key}>\n{text}\n</parameter>\n</function>\n</tool_call>"
            );
            let calls = ToolCallFormat::XmlFunction
                .parse(&section, std::slice::from_ref(&tool), ids())
                .unwrap();
            let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
            args[key].clone()
        };
        let cases = [
            // `anyOf`/`oneOf` branches give the types, as generated
            // schemas write optional values.
            ("opt_int", "5", serde_json::json!(5)),
            ("opt_int", "null", Value::Null),
            ("one_of", "true", serde_json::json!(true)),
            ("one_of", "[1]", serde_json::json!([1])),
            // An unconstrained branch: the value stays text.
            ("open", "5", serde_json::json!("5")),
            // JSON of a type the schema does not allow stays text.
            ("int", "true", serde_json::json!("true")),
            ("int", "5.5", serde_json::json!("5.5")),
            ("int", "\"5\"", serde_json::json!("\"5\"")),
            ("int", "null", serde_json::json!("null")),
            // An integral float is the integer; surrounding spaces go.
            ("int", "5.0", serde_json::json!(5)),
            ("int", " 7 ", serde_json::json!(7)),
            ("num", "5", serde_json::json!(5)),
            ("num", "2.5", serde_json::json!(2.5)),
            ("obj", "", serde_json::json!({})),
            ("arr", "", serde_json::json!([])),
            ("obj", "[1]", serde_json::json!("[1]")),
            // With a string allowed, only `null` is read, and only where
            // null is allowed too.
            ("str_or_null", "null", Value::Null),
            ("str_or_null", "42", serde_json::json!("42")),
            ("str", "null", serde_json::json!("null")),
        ];
        for (key, text, want) in cases {
            assert_eq!(value(key, text), want, "{key} = {text:?}");
        }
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
