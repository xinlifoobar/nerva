# Tool use design

> **Status:** T1 (`agent-sandbox`), T2 (tool calls in `inference`) and T3
> (the server: IR endpoint and generation path) are implemented. Rendered
> prompts are checked against `transformers` for Qwen3 and LFM3
> (`scripts/inference/chat_template_fixtures.py`); with real weights (run by
> hand, not in CI), Qwen3-4B and LFM3-1.7B each return a parsed
> `run_command` call over the IR endpoint. T5 (the agent loop in
> `harness-core`) and T6 (`read_file` and `run_command` in
> `harness-plugin`, and the `nerva` REPL showing calls, asking before
> commands and cancelling a turn on Ctrl-C) are implemented. The Messages
> API (T4, [#92](https://github.com/xinlifoobar/nerva/issues/92)) is design only.
> See [Milestones](#milestones).

This document describes how Nerva becomes an agent: a model that can call
tools, a harness that runs them inside a sandbox and feeds the results back,
and a CLI that shows each step and asks before anything runs. It touches every
crate, so it fixes the contracts between them: tool calls in the IR and the
chat template, how a model's tool-call text is parsed, the new fields of the
IR endpoint and the Messages API, the `agent-sandbox` API, the agent loop in
`harness-core`, the first tools in `harness-plugin`, and what `cli` shows.

Tool use is served over the Messages API too, not only to Nerva's own
harness. Agent harnesses that speak the Messages API can then drive a local
model through `nerva-server`, and Nerva's harness is tested against the same
generation path they use.

## Goals and non-goals

Goals for the first version:

- A local model (Qwen3 or LFM3) can call tools during a turn. The harness runs
  them and loops until the model answers in text.
- Tool definitions and tool calls go through each model's own chat template,
  so the prompt is the one the model was trained on.
- The model's tool-call text is parsed into structured calls in the generation
  path. Clients never see raw `<tool_call>` markup.
- The Messages API supports `tools`, `tool_use` and `tool_result` blocks and
  `stop_reason: "tool_use"`, whole and streamed, so Messages API agent
  harnesses work against `nerva-server`.
- `agent-sandbox` runs a command with a timeout, an output cap and a working
  directory, and kills the whole process tree when time runs out.
- Two official tools: `read_file` and `run_command`.
- The `nerva` REPL shows tool calls and results, and asks the user before each
  command runs.

Non-goals for the first version:

- Forcing a call (`tool_choice` `any` or `tool`) and grammar-constrained
  decoding. The model decides when to call a tool, and malformed calls are
  handled after the fact (see [Parsing tool calls](#parsing-tool-calls)).
- Server tools (web search, code execution and the like run by the API
  itself) and client tool types other than custom tools with a JSON schema.
- Streaming a call's arguments as they are generated. A call is sent whole,
  once generation ends.
- Thinking. `enable_thinking=false` stays as today.
- Running several tool calls in parallel. Calls in one reply run in order.
- OS-level isolation (namespaces, Landlock, seccomp, AppContainer). The v1
  sandbox bounds execution; it is not a security boundary. User approval is
  what keeps v1 safe (see [Safety](#safety)).
- The plugin API: loading, discovery and lifecycle of third-party plugins.
- Saving sessions to disk, planning, and context compaction.

## Overview

```text
 cli ──────────── renders Events, answers approval prompts
  │
  ▼
 harness-core ─── Session::send: the agent loop
  │   ▲             model step ─► tool calls? ─► approve ─► run ─► loop
  │   │ Tool trait     │                               │
  │   └ harness-plugin │ (read_file, run_command)      │
  │                    ▼                               ▼
  │      POST /nerva/v1/generate                 agent-sandbox
  │      (tools, tool_calls, role "tool")        (run, timeout, tree kill)
  ▼
 inference-server ─── validates the IR, splits text from tool calls;
  │                   Messages API clients get the same calls as tool_use blocks
  │
  ▼
 inference ────────── renders tools with the chat template,
                      parses the model's tool-call text
```

One turn, for "how many lines does README.md have?":

1. `cli` calls `Session::send` with the user's text.
2. The harness sends the conversation and the tool definitions to the IR
   endpoint.
3. The server renders them with the model's template. The model writes
   `<tool_call>{"name": "run_command", "arguments": {"command": "wc -l README.md"}}</tool_call>`.
4. The server parses that into a `ToolCall` and ends the reply with
   `stop_reason: tool_use`.
5. The harness emits a `ToolCall` event. `cli` prints it and asks the user.
   The user approves.
6. The harness runs the tool, which runs the command through `agent-sandbox`,
   and adds the result to the conversation as a `tool` message.
7. The harness asks the model again. This time it answers in text, and the
   turn ends.

## IR changes

The IR (`inference::chat`) grows the fields the chat templates already read.
Hugging Face templates take OpenAI-shaped messages: an assistant message has
`tool_calls`, and a tool result is a message with `role: "tool"`. Mirroring
that shape keeps the template input a direct translation of the IR.

```rust
pub struct GenerateRequest {
    pub messages: Vec<Message>,
    /// Tools the model may call. Empty means none, and the template is
    /// rendered exactly as today.
    pub tools: Vec<ToolSpec>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
}

pub struct Message {
    pub role: Role,
    /// The text. May be empty for an assistant message that only calls tools.
    pub content: String,
    /// Calls the assistant made in this message. Empty for other roles.
    pub tool_calls: Vec<ToolCall>,
    /// For a `Tool` message: the id of the call this is the result of.
    pub tool_call_id: Option<String>,
}

pub enum Role {
    System,
    User,
    Assistant,
    /// The result of a tool call.
    Tool,
}

/// A tool the model may call.
pub struct ToolSpec {
    /// `[A-Za-z0-9_-]{1,64}`, unique within the request.
    pub name: String,
    /// What the tool does, for the model.
    pub description: String,
    /// JSON Schema of the arguments, as JSON text. Must be an object.
    pub parameters: String,
}

/// One call the model made.
pub struct ToolCall {
    /// Assigned by the server; the matching `Tool` message repeats it.
    pub id: String,
    /// The name of a tool in the request.
    pub name: String,
    /// The arguments, as JSON text of an object.
    pub arguments: String,
}

pub enum StopReason {
    EndTurn,
    MaxTokens,
    StopSequence(String),
    /// The model ended its turn after calling one or more tools.
    ToolUse,
}

pub enum StreamEvent {
    TextDelta(String),
    /// A complete tool call. Sent after the last `TextDelta`, in order.
    ToolCall(ToolCall),
    Stop { reason: StopReason, usage: Usage },
}
```

**JSON as text in the IR.** `inference` has no serde, and its IR types stay
plain Rust. Schemas and arguments are carried as JSON text, and checked to be
JSON objects where they enter (the IR endpoint's validation, and the parser
that produces them). To render them, `chat_template` parses the text into a
`minijinja::Value`. That needs `serde_json` as a direct dependency of
`inference`; it is already in its dependency tree through minijinja's `json`
feature, so the build does not grow. The IR's public types still do not
derive serde.

**Ids.** Models do not write call ids. The server assigns them, `call_` plus a
counter that is unique for the lifetime of the server process. Results only
answer the calls of the assistant message right before them, so ids need to
be unique only within one message, and a restarted server, which counts from
`call_1` again, does not break a conversation that already has one. Templates mostly ignore ids (LFM3's
uses them only to merge consecutive results of the same call).

**IR rules** added to `ir::validate`, the loosest any API will need:

- Tool names are unique and match `[A-Za-z0-9_-]{1,64}`. `parameters` parses as
  a JSON object.
- Only assistant messages have `tool_calls`. Each call's `arguments` parse as
  a JSON object, and ids are unique within their message. A call's `name`
  need not be one of `tools`, so a harness can offer fewer tools later in a
  conversation than earlier.
- A `Tool` message has a `tool_call_id` that names a call of the nearest
  assistant message before it. Other roles have none.
- A final assistant message with `tool_calls` is refused: a prefill is text
  only.

## Chat template

`ChatTemplate::render` takes the tools alongside the messages and passes them
the way `transformers`' `apply_chat_template(messages, tools=...)` does:

- `tools`: a list of `{"type": "function", "function": {"name", "description", "parameters"}}`,
  with `parameters` parsed from its JSON text. Omitted when there are none, so
  the prompt without tools is byte-for-byte what it is today.
- Each message: `role` (`"tool"` for `Role::Tool`), `content`, and when
  present `tool_calls` as
  `[{"id", "type": "function", "function": {"name", "arguments"}}]` with
  `arguments` parsed into a mapping, and `tool_call_id`. LFM3's template
  refuses arguments given as a string, and Qwen3's accepts either, so a
  mapping is the form both take.

Both templates already handle these fields. In short:

| | Qwen3 | LFM3 |
|---|---|---|
| Tool list | Appended to the system turn inside `<tools></tools>`, one JSON object per line, with an instruction on how to call | Appended to the system turn inside `<tools></tools>`, one JSON object per line |
| A call | `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` | `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` |
| A result | A `user` turn: `<tool_response>\n...\n</tool_response>`; consecutive results share one turn | A `tool` turn: `<tool_response>\n...\n</tool_response>` |

The rendered prompts are checked against `transformers` output for the same
conversations (see [Testing](#testing)).

## Parsing tool calls

The text a model writes for a call is part of its prompt format, like the chat
template, so the parser lives in `inference` (a `tool_call` module), next to
`chat_template`. This replaces the note in
[model-support.md](model-support.md#chat-template) that parsing would be the
server's job. The server calls the parser; it holds no model-specific syntax.

**Which format.** The format belongs to the template, not the architecture:
Qwen3 and Qwen3-Coder share an architecture but write calls differently.
`ToolCallFormat::detect(template_source)` picks one when the template is
compiled:

| Format | Detected by | Models | Call body |
|---|---|---|---|
| `JsonInTags` | `<tool_call>` and `"arguments"` in the template | Qwen3, Hermes-style | One JSON object with `name` and `arguments` |
| `XmlFunction` | `<function=` in the template | LFM3, Qwen3-Coder | `<function=NAME>` with one `<parameter=K>` block per argument |
| none | neither | | Requests with `tools` are refused with a 400 |

Both formats wrap each call in `<tool_call>` … `</tool_call>`, so the start
marker is shared.

**XML parameter values.** `<parameter=K>` holds text. LFM3's template writes
strings as they are and everything else as JSON (`render_value`). The parser
reverses that with the tool's schema. A parameter's types come from its
`type` (one name or a list) or, failing that, from the `type`s of its `anyOf`
or `oneOf` branches, which is how generated schemas write optional values. A
parameter that may be a string (or has no types) stays a string, except
`null` where null is allowed too. Any other value is parsed as JSON and kept
if its type is allowed: an integral number such as `5.0` counts as an
integer, and empty text as an empty object or array. Otherwise it stays a
string, for the tool to refuse. vLLM's Qwen3-Coder parser reads values the
same way.

**What counts as a call.** Everything from the first `<tool_call>` to the end of
the reply is the tool-call section. The text before it is the message's
`content`, with trailing whitespace removed. In the section, each
`<tool_call>` … `</tool_call>` block is one call; whitespace between blocks is
ignored.

**Malformed calls.** If the section does not parse (bad JSON, an unknown tool
name, a missing `</tool_call>` because `max_tokens` cut it off, or other text
between blocks), the reply keeps the whole text as `content` and has no
calls, with the stop reason generation ended with. Nothing the model wrote is
lost, and the harness sees an ordinary text reply. Asking the model to retry
is the harness's choice, not the server's.

**Stop reason.** Calls are returned only when generation ended at an
end-of-turn token. That reply has `StopReason::ToolUse`. Qwen3 and LFM3 end
the turn with `<|im_end|>` after their calls, so this is the usual case.

If generation ended any other way (`max_tokens` or a stop sequence), the
tool-call section is treated as malformed, even when every block in it is
complete. The reply is text with that stop reason (`MaxTokens` or
`StopSequence`). A reply cut off mid-turn may have been about to write more
calls or change its mind, and running half a plan is worse than not running
it. This also gives clients one rule: `tool_use` means the calls are final and
complete. Raising `max_tokens` and asking again is up to the harness.

## Generation path

`Generator::run` already holds back text that might be the start of a stop
sequence. Tool calls reuse that:

- The start marker `<tool_call>` is held back like a stop sequence prefix, so
  no part of it is streamed as text. Trailing whitespace is held back too, so
  that the streamed text matches `content` with its trailing whitespace
  removed.
- When the marker matches, the generator stops emitting `TextDelta`s and
  collects the rest of the reply.
- When generation ends, it parses the collected text. If it parses, it sends
  one `StreamEvent::ToolCall` per call and then `Stop` with `ToolUse`. If not,
  it sends the held-back text as a last `TextDelta`, then `Stop`.

Joining the deltas still gives the non-streamed `content`, and the
non-streamed response is still the same `run` with its events collected. The
marker is only looked for when the request has tools, so requests without
tools behave exactly as today.

Decoding keeps special tokens (`Tokenizer::decode` passes
`skip_special_tokens = false`), so the markers reach the parser even where the
tokenizer has them as added tokens.

## IR endpoint contract

The JSON follows the IR. Request, after one tool call:

```json
{
  "model": "Qwen3-4B",
  "tools": [
    {
      "name": "run_command",
      "description": "Run a shell command in the workspace.",
      "parameters": {
        "type": "object",
        "properties": { "command": { "type": "string" } },
        "required": ["command"]
      }
    }
  ],
  "messages": [
    { "role": "user", "content": "How many lines does README.md have?" },
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        { "id": "call_7", "name": "run_command", "arguments": { "command": "wc -l README.md" } }
      ]
    },
    { "role": "tool", "tool_call_id": "call_7", "content": "120 README.md" }
  ],
  "max_tokens": 512
}
```

- On the wire, `parameters` and `arguments` are JSON objects, not strings. The
  `ir` module converts them to and from the IR's JSON text.
- `tools`, `tool_calls` and `tool_call_id` are optional and omitted when empty,
  so every request that is valid today stays valid and means the same.

Response with calls:

```json
{
  "model": "Qwen3-4B",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      { "id": "call_7", "name": "run_command", "arguments": { "command": "wc -l README.md" } }
    ]
  },
  "stop_reason": { "type": "tool_use" },
  "usage": { "input_tokens": 310, "output_tokens": 27 }
}
```

Streamed, a call is one event after the text:

```text
event: tool_call
data: {"type":"tool_call","id":"call_7","name":"run_command","arguments":{"command":"wc -l README.md"}}

event: stop
data: {"type":"stop","stop_reason":{"type":"tool_use"},"usage":{"input_tokens":310,"output_tokens":27}}
```

New 400s: any [IR rule](#ir-changes) above broken, and `tools` given for a
model whose template has no recognised [format](#parsing-tool-calls).

## Messages API

The Messages adapter maps tool fields onto the same IR, so a Messages API
client and Nerva's harness get identical calls from the same conversation.

**Request.**

| Messages API | IR |
|---|---|
| `tools[]`: `{name, description?, input_schema}` | `ToolSpec { name, description, parameters: input_schema }`; a missing description is empty |
| `tool_choice` omitted or `{"type": "auto"}` | Tools as given |
| `tool_choice: {"type": "none"}` | No tools sent to the template; the model answers in text |
| `tool_choice` `any` or `tool` | 400: forcing a call needs constrained decoding (non-goal) |
| `disable_parallel_tool_use: true` (inside `tool_choice`) | Only the first parsed call is returned |
| Assistant `tool_use` block `{id, name, input}` | An entry of the assistant message's `tool_calls` |
| Assistant `text` blocks | The message's `content`, joined; a `text` block after a `tool_use` block is a 400, since the IR keeps text before calls |
| User `tool_result` block `{tool_use_id, content, is_error?}` | A `Role::Tool` message with `tool_call_id = tool_use_id`, before any user text of the same message; `content` is a string or `text` blocks, joined; `is_error: true` prefixes the content with `Error: ` |
| User `text` blocks after the `tool_result` blocks | One `Role::User` message after the tool messages |

The Messages API rules still apply on top of the IR's: roles alternate
user/assistant, and every `tool_use` in an assistant message must be answered
by a `tool_result` in the next user message, before any text. Call ids are
opaque strings: the server assigns its own, and accepts any non-empty id a
client sends back, so a conversation started elsewhere can continue here.

**Fields harnesses send that change nothing.** Agent harnesses routinely send
`cache_control` on blocks, tools and the system prompt, and `metadata`
(`user_id`). Neither changes the generated tokens: this server has no prompt
cache to steer and keeps no per-user state. Both are accepted and ignored,
which relaxes the rule in
[inference-server.md](inference-server.md#field-mapping) that unsupported
fields are errors. Fields that would change the output, such as `top_k`,
`thinking` or image blocks, are still a 400, so a client never gets a silently
different distribution.

**Response.**

```json
{
  "id": "msg_01…",
  "type": "message",
  "role": "assistant",
  "model": "Qwen3-4B",
  "content": [
    { "type": "text", "text": "Let me count them." },
    { "type": "tool_use", "id": "call_7", "name": "run_command", "input": { "command": "wc -l README.md" } }
  ],
  "stop_reason": "tool_use",
  "stop_sequence": null,
  "usage": { "input_tokens": 310, "output_tokens": 35 }
}
```

The text block is left out when `content` is empty, as today.

**Streaming.** Text streams as today. Each call is a block of its own, sent
whole once generation ends, with its arguments in one `input_json_delta`:

```text
event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_7","name":"run_command","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"wc -l README.md\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":35}}
```

The real API may split `partial_json` into many pieces; clients join them, so
one piece is valid.

### Chat Completions

`POST /v1/chat/completions` (S3) maps its tool fields onto the same IR.
Nothing in the IR or the generation path changed for it.

| Chat Completions API | IR |
|---|---|
| `tools[]`: `{type: "function", function: {name, description?, parameters?, strict?}}` | `ToolSpec`; a missing description is empty, missing `parameters` is `{"type":"object","properties":{}}`, `strict: true` is a 400 |
| `tool_choice` omitted or `"auto"` | Tools as given |
| `tool_choice: "none"` | No tools sent to the template |
| `tool_choice` `"required"` or a named function | 400: forcing a call needs constrained decoding (non-goal) |
| `parallel_tool_calls: false` | Only the first parsed call is returned |
| Assistant `tool_calls[]`: `{id, type: "function", function: {name, arguments}}`, `arguments` a JSON string | `ToolCall`, `arguments` as the client's text, which must parse as an object |
| `role: "tool"` with `tool_call_id`, content a string or `text` parts | `Role::Tool` |
| `finish_reason: "tool_calls"` | `StopReason::ToolUse` |

The response's `message.content` is `null` when the reply only calls tools.
Streamed, each call is one chunk, sent whole once generation ends, with its
position in the reply:

```text
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1766188800,"model":"Qwen3-4B","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_7","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"wc -l README.md\"}"}}]},"logprobs":null,"finish_reason":null}]}
```

Clients join `arguments` pieces per `index`, so one piece is valid.

## agent-sandbox

`agent-sandbox` runs one command and returns what it did. It knows nothing
about tools or models.

```rust
/// Where and how commands run. Cheap to clone.
pub struct Sandbox { /* root, limits */ }

impl Sandbox {
    /// Commands run with `root` as their working directory, unless a request
    /// names a directory inside it.
    pub fn new(root: PathBuf, limits: Limits) -> Result<Self, SandboxError>;

    /// `path` resolved against the root. Refused if it leaves the root,
    /// after `..` and symlinks are resolved.
    pub fn resolve(&self, path: &Path) -> Result<PathBuf, SandboxError>;

    /// Runs `cmd` to completion, until the timeout, or until `cancel`
    /// resolves. Dropping the returned future kills the command too.
    pub async fn run(
        &self,
        cmd: &CommandSpec,
        cancel: impl Future<Output = ()>,
    ) -> Result<Output, SandboxError>;
}

pub struct Limits {
    pub timeout: Duration,        // default 60 s
    pub max_output_bytes: usize,  // per stream; default 64 KiB
}

pub struct CommandSpec {
    pub program: String,
    pub args: Vec<String>,
    /// Relative to the root; checked with `resolve`.
    pub cwd: Option<PathBuf>,
    /// Added to a cleared environment, see below.
    pub env: Vec<(String, String)>,
    /// Written to the child's stdin, which is then closed. `None` gives the
    /// child no stdin at all (null), see below.
    pub stdin: Option<Vec<u8>>,
}

pub struct Output {
    /// `None` if the process was killed.
    pub exit_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// Bytes past `max_output_bytes` were dropped.
    pub truncated: bool,
    pub timed_out: bool,
    /// `cancel` resolved before the command finished.
    pub cancelled: bool,
    pub duration: Duration,
}
```

- **Async on tokio** (`tokio::process`), since the harness is async. Output is
  read concurrently from both pipes, so a child that fills one pipe cannot
  deadlock; bytes past the cap are read and dropped, so the child is never
  blocked on a full pipe.
- **Process tree.** Ending a command must end everything it started:
  `sh -c "sleep 100"` leaves `sleep` holding the pipes if only `sh` is killed,
  and reading the output would wait for it. On Unix the child calls `setsid`
  before `exec`, which makes it the leader of a new session and process group
  and detaches it from the terminal, so a command cannot read the user's TTY
  (an `ssh` password prompt, say) and the whole group can be signalled. On
  Windows the child is started suspended, put in a Job Object with
  `KILL_ON_JOB_CLOSE`, then resumed, so it cannot start a process before it is
  in the job. The platform code sits behind two crate-private traits, `Os`
  (prepare the command, take hold of the spawned child's tree, spell a
  canonical path simply: Windows drops the `\\?\` prefix that `cmd.exe`
  refuses as a working directory) and
  `ProcessTree` (terminate, kill, kill on drop), with one implementation per
  platform in `sys/unix.rs` and `sys/windows.rs`; `run` is written against the
  traits only. Those two files are the only `unsafe` in the crate
  (module-scoped `#[allow(unsafe_code)]`, a `// SAFETY:` comment on each
  block). See [Open questions](#open-questions) for why no crate does this
  for us.
- **stdin.** With `stdin: None` the child gets a null stdin, not an inherited
  or open pipe. A command that probes stdin (`rg` does) or waits for input
  would otherwise hang until the timeout.
- **Environment.** Cleared, then `PATH`, `HOME`/`USERPROFILE`, `LANG` and, on
  Windows, `SYSTEMROOT`, `TEMP` and `TMP` are copied from the parent, then
  `env` is applied. Secrets in the user's environment do not leak into
  commands by default.
- **Not a security boundary.** The root only sets the working directory and
  what `resolve` accepts. A command can still read and write anything the user
  can. Real isolation is a later milestone.

### Lifecycle

A `Sandbox` is configuration, not a running thing: a root and limits. It
holds no process and no OS resource between calls, and it never sees the
conversation. Everything that runs lives inside one `run` call.

| Stage | What happens |
|---|---|
| Create | The front end calls `Sandbox::new(root, limits)` once at startup and gives a clone to each `Session` it creates (in its `ToolContext`). Sessions made with `/new` share the same root and limits |
| Run | Each tool call that runs a command calls `run` once: a new process tree, started as described above, and gone when `run` returns. Nothing carries over to the next call |
| Finish | The command exits. Output is read until both pipes close |
| Time out | `Limits::timeout` passes: the whole tree is killed at once (`SIGKILL` to the group, or `TerminateJobObject`). `timed_out` is set |
| Cancel | `cancel` resolves, because the user interrupted the turn: on Unix the group gets `SIGTERM`, then `SIGKILL` after a 500 ms grace period, so a command can clean up (remove a lock file, say). Windows has no `SIGTERM` for console processes, so the job is terminated at once. `cancelled` is set |
| Drop | The `run` future is dropped before it finishes, because its session or the whole program is going away: a drop guard kills the tree synchronously (`killpg`, or closing the job handle). Nothing is left running |
| Parent dies | Nerva itself is killed (`SIGKILL`, a crash). On Windows the job handle closes with the process, which kills the tree. On Linux the child sets `PR_SET_PDEATHSIG` before `exec`, so it gets `SIGTERM` when Nerva dies; its own children are not covered. macOS has no equivalent, and orphans there are accepted for v1. See the note below on which thread spawns |

`PR_SET_PDEATHSIG` fires when the *thread* that forked the child exits, not
the process. Two rules keep it from killing a command while Nerva is still
running:

- `run` spawns from the async context it is awaited in, which is a tokio
  worker thread (or the main thread on a current-thread runtime). Those
  threads live as long as the runtime, and the runtime stops only when Nerva
  exits. `run` never spawns from `spawn_blocking`, whose pool threads exit
  after sitting idle. If that ever has to change, spawning moves to one
  dedicated long-lived thread.
- As Codex does, the parent pid is recorded before `fork`. After `prctl` the
  child checks `getppid()` against it and exits at once if the parent is
  already gone, which covers a parent that dies between `fork` and `prctl`.

Two guards keep `run` from hanging when a process escapes the kill (a
double-forked daemon, or one that calls `setsid` itself and so leaves the
group):

- After the command ends or is killed, output is read for at most 2 s more.
  Then the pipes are dropped and `truncated` is set, so a grandchild still
  holding them cannot keep the turn open.
- `kill_on_drop(true)` on the tokio child, so the direct child dies even if
  the group signal failed.

This is the same shape as Codex's exec path (`codex-rs/core/src/exec.rs`,
`spawn.rs` and `utils/pty/src/process_group.rs`): a fresh process per call,
`setsid`, `PR_SET_PDEATHSIG`, `kill_on_drop`, an immediate group kill on
timeout, `SIGTERM` then `SIGKILL` on cancel, and a 2 s drain limit.

## harness-core

### Tools

`harness-core` defines what a tool is and runs it; `harness-plugin` provides
the tools. There are two from the start (`read_file`, `run_command`), so a
trait is warranted.

```rust
pub trait Tool: Send + Sync {
    /// Name, description and argument schema, as sent to the model.
    fn spec(&self) -> ToolSpec;
    /// Whether the front end must approve each call.
    fn needs_approval(&self) -> bool;
    /// Runs one call. `args` has been checked to be a JSON object.
    fn call<'a>(
        &'a self,
        args: serde_json::Value,
        cx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>>;
}

/// What a tool may use. Tools reach processes and the filesystem through
/// it, so `harness-plugin` never depends on `agent-sandbox` directly.
pub struct ToolContext {
    pub sandbox: agent_sandbox::Sandbox,
    /// Fires when the user cancels the turn: a `tokio::sync::watch`
    /// receiver, cloneable, whose change a tool can await. A long-running
    /// tool passes it on (`run_command` gives it to `Sandbox::run`).
    pub cancel: tokio::sync::watch::Receiver<bool>,
}

pub struct ToolOutput {
    /// Sent to the model as the `tool` message's content.
    pub content: String,
    /// The call failed; `content` says why.
    pub is_error: bool,
}
```

The future is boxed because `async fn` in a trait cannot be used through
`dyn Tool`. A tool's failure (a missing file, a non-zero exit) is a
`ToolOutput` with `is_error`, which the model reads and can react to; it is
not an error of the harness. `harness-core` re-exports the sandbox types tools
need, so the dependency rules hold: `harness-plugin -> harness-core ->
agent-sandbox`.

### The agent loop

`Session` gets a set of tools at creation, and `send` runs a whole turn:

```text
send(user text):
  push the user message
  for step in 1..=max_steps:
      reply = model(history, tool specs)            streams Text events
      push the reply (text and tool_calls)
      if reply has no tool_calls: end the turn       TurnEnd
      for each call, in order:
          emit ToolCall
          unknown tool or bad arguments -> error result
          needs approval and the user declines -> "declined by the user" result
          otherwise run it                            ToolResult
          push a tool message with the result
  step limit reached: end the turn with StepLimit
```

- **Events.** The front end passes `on_event: impl FnMut(Event)`, and
  `Session::send_turn` returns how the turn ended:

  ```rust
  pub enum Event {
      Text(String),
      ToolCall(ToolCall),
      ToolResult { id: String, output: ToolOutput },
  }

  pub struct TurnEnd {
      pub reason: TurnEndReason,
      /// The text of the turn's last model reply.
      pub text: String,
      pub usage: Usage,
  }

  pub enum TurnEndReason {
      /// The model answered without calling a tool.
      Done(StopReason),
      /// `max_steps` model calls were made.
      StepLimit,
      /// The front end cancelled the turn.
      Cancelled,
  }
  ```

  `usage` adds up every model call in the turn.
- **Approval.** The front end also passes
  `approve: impl FnMut(&ToolCall) -> Approval`, called before each call of a
  tool that `needs_approval`. `Approval` is `Allow`, `Deny`, or
  `AllowForSession` for that tool. A declined call is not an error: the model
  is told, and the turn goes on.

  `Allow` covers that one call and is never remembered. Only
  `AllowForSession`, given by the user in answer to the prompt for a call,
  adds the tool to the session's allowed set; nothing else writes to that
  set. Codex had a bug here (`openai/codex#4626`): on its "failed in the
  sandbox, retry outside it?" prompt, a one-time approval was stored as a
  session approval, so one "yes" turned the sandbox off for the rest of the
  session. Nerva has no retry path in v1, and when one is added it must keep
  the two answers apart. The set lives in the `Session` and is gone with it.
- **Cancelling a turn.** `send` also takes a `cancel` future, which the front
  end resolves when the user interrupts (Ctrl-C in the REPL). A streaming
  model call is dropped. A running tool sees the cancellation through
  `ToolContext`, and `run_command` passes it to `Sandbox::run`, which stops the
  command as in [Lifecycle](#lifecycle). The cancelled call's result says it
  was cancelled by the user (a tool gets 2 s to stop by itself before it is
  dropped), later calls of the same reply get a "not run" result, the steps
  completed so far stay in the history, and the turn ends with
  `TurnEndReason::Cancelled`. A turn cancelled or failed before its first
  model reply leaves the history as it was.
- **Limits.** `SessionConfig` gains `max_steps` (default 16). Each tool result
  is cut to 16 KiB before it enters the history, with a note saying so, to
  protect the context window; the cut is the harness's, independent of the
  sandbox's byte cap.
- **History on failure.** Today a failed `send` leaves the history unchanged.
  With tools a turn can have run commands before it fails, so rolling it back
  would hide side effects from the model. Instead every completed step stays
  in the history; a failure drops only the model call that failed. The user
  can retry or `/clear`.
- **No context management yet.** A conversation that outgrows the context gets
  the server's 400, as today.

## harness-plugin: the first tools

`harness_plugin::official_tools() -> Vec<Box<dyn Tool>>` returns:

| Tool | Arguments | Approval | Does |
|---|---|---|---|
| `read_file` | `path`, optional `offset` and `limit` (lines) | No | Reads a UTF-8 text file inside the sandbox root, found with `Sandbox::resolve`. Returns numbered lines |
| `run_command` | `command` | Yes | Runs `command` with the platform shell (`sh -c` on Unix, `powershell -NoProfile -NonInteractive -Command` on Windows) through `Sandbox::run`. Returns the exit code, stdout and stderr, and says when output was cut or the command timed out |

The shell is named in `run_command`'s description, so the model knows which
syntax to write. Plugin loading and discovery are out of scope; this one
function is the whole plugin API for now.

## cli

- The `nerva` REPL creates its sessions with `official_tools()` and a sandbox
  rooted at the current directory. A new `--workdir DIR` flag picks another
  root.
- Events are printed as they arrive: text as today; a call as one line with
  its name and arguments; a result as its first few lines, dimmed, with a
  count of the lines left out.
- Before a call that needs approval, the REPL prints the call and reads
  `y`, `n` or `a` (allow this tool for the rest of the session). Approval is
  per session; nothing is remembered across runs.
- Ctrl-C during a turn cancels the turn (see
  [The agent loop](#the-agent-loop)) instead of exiting the REPL; Ctrl-C at
  the prompt exits as today.

## Safety

v1 relies on the user, not on isolation:

- Every `run_command` call is shown and needs a `y` before it runs. `a` is an
  explicit opt-in per session, and the only way a call is remembered.
- `read_file` cannot leave the sandbox root. It does not need approval because
  it changes nothing.
- Commands run with a cleared environment, no stdin, a timeout and capped
  output, and their whole process tree is killed on timeout, on cancel and
  when their session goes away.
- The model's text is never run directly: only a parsed call to a known tool,
  with arguments that are a JSON object, reaches a tool.

## Testing

Tests stay deterministic, with no network and no real weights:

- **Templates.** A script under `scripts/` renders conversations with tools,
  tool calls and results with `transformers`' `apply_chat_template` for the
  Qwen3 and LFM3 templates, and writes the prompts to
  `crates/inference/tests/fixtures/`. `ChatTemplate::render` must match them
  byte for byte. A conversation without tools must render as it does today.
- **Parser.** Unit tests for each format: one call, several calls, text before
  the calls, XML values of each JSON type, and each kind of malformed section
  (which must come back as plain text).
- **Generation path.** Unit tests feed token text to `run` piece by piece and
  check that the marker is never streamed, deltas join to `content`, and the
  events and stop reason are right. Complete calls followed by `max_tokens`
  or a stop sequence, with no end-of-turn token, must come back as text with
  `MaxTokens` or `StopSequence`. The tiny fixture models cannot be made to
  write calls, so this is tested below the engine.
- **IR endpoint.** JSON round trips and every new validation rule.
- **Messages API.** Field mapping in both directions, each new 400, ignored
  `cache_control` and `metadata`, and the streamed event sequence for a reply
  with text and two calls. The same conversation through the Messages API and
  the IR endpoint must give the same calls at temperature 0.
- **Sandbox.** Real commands with platform `cfg`s: exit codes, stdout and
  stderr, output cap, `cwd` outside the root refused, and a command that reads
  stdin gets end-of-file at once. Timeout, cancel and drop each on a command
  whose child outlives its parent: `run` returns promptly and no process of
  the tree is left (checked by pid). On Unix, a cancelled command that traps
  `SIGTERM` gets to run its handler. A grandchild that escapes the group and
  keeps the pipes open does not keep `run` past the drain limit.
- **Agent loop.** A scripted IR server (axum, already a dev-dependency of
  `harness-core`) answers each request with the next canned reply. Tests
  cover a call followed by text, a denied call, an unknown tool, the step
  limit, a failure halfway through a turn, a turn cancelled during a model
  call and during a tool call, and that `Allow` is not remembered while
  `AllowForSession` is.
- **End to end.** An ignored test with a real Qwen3-4B asks a question that
  needs `read_file` and checks that the tool was called.

## Milestones

Each milestone lands as a series of small PRs. T1 and T2 do not depend on
each other and can go in parallel, and so do T4 and T5 once T3 is in.

| Milestone | Crate | Scope | Done when |
|---|---|---|---|
| **T1: sandbox** (done) | `agent-sandbox` | `Sandbox`, `Limits`, `CommandSpec`, `Output`; `run` with timeout, cancel, kill on drop, output cap and drain limit, null stdin, cleared environment, `setsid` and `PR_SET_PDEATHSIG` on Unix and Job Objects on Windows; `resolve` | Sandbox tests pass on Linux and Windows CI, including timeout, cancel and drop on an orphaned child |
| **T2: tool calls in `inference`** (done) | `inference` | IR fields (`tools`, `tool_calls`, `tool_call_id`, `Role::Tool`, `StopReason::ToolUse`, `StreamEvent::ToolCall`); rendering them with the chat template; `ToolCallFormat` detection and both parsers; the fixture script | Rendered prompts match `transformers` for Qwen3 and LFM3; parser tests pass; prompts without tools are unchanged |
| **T3: server** (done) | `inference-server` | IR endpoint JSON and validation; call ids; holding back the marker, collecting and parsing calls in `Generator::run`; the `tool_call` event | Generation-path and endpoint tests pass; a `curl` against Qwen3-4B with a tool returns a parsed call |
| **T4: Messages API tools** ([#92](https://github.com/xinlifoobar/nerva/issues/92)) | `inference-server` | `tools`, `tool_choice` (`auto`, `none`, `disable_parallel_tool_use`), `tool_use` and `tool_result` blocks, `stop_reason: "tool_use"`, streamed `tool_use` blocks; accept and ignore `cache_control` and `metadata`; update inference-server.md | Messages API tests pass; a Messages API agent harness pointed at `nerva-server` with Qwen3-4B completes a turn that calls a tool |
| **T5: agent loop** (done) | `harness-core` | `Tool`, `ToolContext`, `ToolOutput`; `ServerProvider` sends tools and reads calls; `Session::send` runs the loop with events, approval (one-time and per session), cancellation, step limit and result truncation | Scripted-server loop tests pass |
| **T6: first tools and CLI** (done) | `harness-plugin`, `cli` | `read_file`, `run_command`, `official_tools()`; event rendering, approval prompt, Ctrl-C cancels a turn, `--workdir` | The ignored end-to-end test passes; a REPL session can answer a question by reading a file |
| **Later** | | Forced `tool_choice` and constrained decoding; streamed arguments; thinking; parallel calls; OS-level isolation ([#98](https://github.com/xinlifoobar/nerva/issues/98)); plugin API ([#93](https://github.com/xinlifoobar/nerva/issues/93)); saved sessions ([#95](https://github.com/xinlifoobar/nerva/issues/95)); context management ([#96](https://github.com/xinlifoobar/nerva/issues/96)) | Scheduled when there is a need |

## Open questions

- **Process-tree kill: our own code or a crate.** Decided in T1: our own code
  on `libc` and `windows-sys`, both already in the dependency tree through
  tokio. `process-wrap` (successor of `command-group`) does not fit: its
  process-group child's `wait` blocks reaping the whole group, so a lingering
  grandchild would hang `run` past the drain limit; it does not kill the
  group on drop; and `PR_SET_PDEATHSIG` would still need a `pre_exec` hook of
  our own.
- **Small models.** Qwen3-0.6B may call tools poorly. If it does, the docs
  should point to Qwen3-4B for agent use, rather than adding workarounds to
  the parser.
- **Windows shell.** PowerShell is more capable than `cmd`, but models are
  trained mostly on POSIX shell commands. Revisit once there is experience
  with real sessions.
