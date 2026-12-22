# Inference server design

> **Status:** S0 to S3 are implemented: the `inference` crate generates
> text, and `inference-server` serves `POST /v1/messages`,
> `POST /v1/chat/completions` and the IR endpoint `POST /nerva/v1/generate`,
> whole or streamed as server-sent events. `harness-core` calls models through
> the IR endpoint and streams replies to the `nerva` CLI. The IR endpoint and
> Chat Completions also take tools and return the calls a model makes (T3 in
> [tool-use.md](tool-use.md#milestones)); the Messages API side of that is
> still design. See [Milestones](#milestones).

This document describes `inference-server`: an HTTP service that exposes the
local [`inference`](inference.md) engine through two widely used LLM APIs, the
Anthropic-style **Messages API** (`POST /v1/messages`) and the OpenAI-style
**Chat Completions API** (`POST /v1/chat/completions`), and through a
Nerva-native **IR endpoint** (`POST /nerva/v1/generate`) for Nerva's own
clients, chiefly `harness-core`. All of them are translated to and from one
internal representation (IR), so the generation path is written once and each
API is a thin adapter; the IR endpoint is the thinnest, since its JSON is the
IR itself.

## Goals and non-goals

Goals for the first version (S1):

- `POST /v1/messages`, non-streaming, text content only.
- Sampling parameters `temperature` and `top_p`, plus `max_tokens` (required by
  the Messages API) and `stop_sequences`.
- One loaded model, one request at a time. This matches the engine's
  batch-size-1 design.
- An IR that the Chat Completions API can be added to later without changing
  the generation path.

Non-goals for the first version:

- Streaming (S2) and the Chat Completions endpoint (S3).
- Tool use, thinking blocks, images and other non-text content.
- `top_k`, penalties, logprobs, `n > 1`.
- Authentication, rate limiting, TLS, multiple models.
- Continuous batching. Requests queue behind each other.

## Crate placement

The server is the crate `crates/inference-server`, with a library and a
binary named `nerva-server`. It depends only on `inference`. `harness-core`
depends on it, and reaches models only through it (see
[architecture.md](architecture.md#dependency-direction)).

```text
   ┌──────────────────┐
   │       cli        │
   └───┬──────────┬───┘
       ▼          │
 harness-plugin   │
       ▼          ▼
   ┌──────────────────┐   HTTP: POST /nerva/v1/generate
   │   harness-core   │ ─────────────────────────────┐
   └───┬──────────┬───┘                              │
       ▼          ▼                                  ▼
 agent-sandbox  ┌──────────────────┐  (binary: nerva-server)
                │ inference-server │ ◄── Messages API clients
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │    inference     │
                └──────────────────┘
```

At build time `harness-core` uses the crate only for the IR and its JSON wire
types (`inference_server::ir`); at run time it is an HTTP client of a
running `nerva-server`. Going through the server rather than linking the
engine keeps one way to reach a model, lets the model run in its own process
(and later on another machine, or behind a router of several servers), and
means the harness is tested against exactly what other clients see.

Why a separate crate:

- **Not inside `inference`.** `inference` is a leaf engine that takes tokens
  and returns tokens. An HTTP stack (`tokio`, `axum`, `serde`) and API
  formats would make it heavier for every user of the engine, such as the
  `generate` tool.
- **Not inside `harness-core` or `cli`.** Serving raw model inference is not
  agent logic: there are no tools, sessions or plans. The server must also run
  without the harness. `cli` reaches inference only through `harness-core`
  (architecture rule 3), so a `nerva serve` subcommand would not fit either.

How work is split between the two crates:

| Concern | Crate | Why |
|---|---|---|
| Tokenizer, sampler, generate loop, stop token ids | `inference` | Already planned there (`tokenizer`, `sampler`, `engine` in [inference.md](inference.md#module-layout)). Token in, token out |
| Chat template | `inference` (`chat_template`) | The prompt format is part of the model, like its tokenizer, and stored in the same file |
| IR: `Message`, `Role`, `GenerateRequest`, `GenerateResponse`, `StopReason`, `Usage` | `inference` (`chat`) | Not tied to any API, and the chat template renders `Message`. `inference-server` re-exports them from `ir`, so `harness-core` needs no direct `inference` dependency |
| IR JSON wire types, IR validation | `inference-server` (`ir`) | A JSON format is an API format. Keeping it here keeps `inference` free of serde; `harness-core` uses the same types to write requests and read responses, so the two sides cannot drift |
| API adapters, HTTP, stop-sequence matching, the request lock | `inference-server` | They are about serving one API request: field names, value ranges, status codes |

## Request flow

```text
HTTP JSON
  │  adapter: ir (S1.5) | messages (S1) | chat (S3)   parse + validate
  ▼
IR GenerateRequest
  │  chat template (the model's Jinja template)
  ▼
prompt text ──tokenizer──► token ids
  │  inference engine: prefill, decode, sample, stop
  ▼
token ids ──tokenizer──► text
  ▼
IR GenerateResponse
  │  adapter                               render
  ▼
HTTP JSON
```

Adapters only convert. Validation that is specific to one API (field names,
value ranges, which fields are allowed) happens in its adapter; the IR adapter
applies only the IR's own rules. Everything after the IR is shared.

## IR

The types live in `inference::chat`. `StopReason` there is why a reply
ended, not the engine's lower-level `inference::StopReason` in tokens.

```rust
/// One generation request, independent of the API it came in through.
pub struct GenerateRequest {
    /// Conversation in order. At most one `System` message, and only first.
    pub messages: Vec<Message>,
    /// Upper bound on generated tokens.
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    /// Text sequences that end generation. Not included in the output.
    pub stop: Vec<String>,
}

pub struct Message {
    pub role: Role,
    /// Text only in v1. Becomes `Vec<ContentPart>` when images or tool
    /// calls are added.
    pub content: String,
}

pub enum Role {
    System,
    User,
    Assistant,
}

pub struct SamplingParams {
    /// 0 means greedy (argmax). Default 1.0.
    pub temperature: f32,
    /// Nucleus sampling mass, in (0, 1]. Default 1.0 (off).
    pub top_p: f32,
}

pub struct GenerateResponse {
    /// The reply, with `role: Assistant`.
    pub message: Message,
    pub stop_reason: StopReason,
    pub usage: Usage,
}

pub enum StopReason {
    /// The model produced an end-of-turn token.
    EndTurn,
    /// `max_tokens` was reached.
    MaxTokens,
    /// One of `GenerateRequest::stop` matched.
    StopSequence(String),
}

pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}
```

Streaming (S2) adds one more type. Every API's event stream is rendered from
it (see [Streaming](#streaming)):

```rust
pub enum StreamEvent {
    /// Newly decoded text. Only complete UTF-8 is emitted.
    TextDelta(String),
    /// Generation ended. Always the last event.
    Stop { reason: StopReason, usage: Usage },
}
```

Value rules in the IR are the loosest ones any API needs:
`temperature >= 0`, `0 < top_p <= 1`, `max_tokens >= 1`. Each adapter applies
its own API's tighter range before building the IR.

## Field mapping

| Messages API | IR | Chat Completions API |
|---|---|---|
| `system` (top-level string or text blocks) | `Message { role: System }`, first | `messages[]` with `role: "system"` (or `"developer"`), first |
| `messages[]` `role: user/assistant` | `Message { role: User/Assistant }` | `messages[]` `role: user/assistant` |
| — | `Message { role: Tool }` | `messages[]` `role: "tool"` with `tool_call_id` |
| `content`: string or `[{type:"text"}]` | `content: String` (blocks joined) | `content`: string or `[{type:"text"}]`; `null` for an assistant message with `tool_calls` |
| `max_tokens` (required) | `max_tokens` | `max_completion_tokens` / `max_tokens` (optional; default up to context limit) |
| `temperature` ∈ [0, 1] | `sampling.temperature` | `temperature` ∈ [0, 2] |
| `top_p` | `sampling.top_p` | `top_p` |
| `stop_sequences` | `stop` | `stop` (string or array) |
| `stream` | S2: `StreamEvent` | `stream` |
| `stop_reason`: `end_turn` / `max_tokens` / `stop_sequence` | `StopReason::EndTurn / MaxTokens / StopSequence / ToolUse` | `finish_reason`: `stop` / `length` / `stop` / `tool_calls` |
| `stop_sequence` (matched text or null) | `StopSequence(s)` | not reported |
| `usage.input_tokens` / `output_tokens` | `Usage` | `usage.prompt_tokens` / `completion_tokens` / `total_tokens` |
| `id: "msg_…"`, `type: "message"`, `role: "assistant"` | added by the adapter | `id: "chatcmpl-…"`, `object: "chat.completion"`, `choices[0]` |

The `model` field in a request must match the name of the loaded model (from
the command line, defaulting to the GGUF file stem), and is echoed back in the
response.

**Unsupported fields are errors, not ignored.** In v1, `tools`, `tool_choice`,
`top_k`, `thinking`, `metadata`, image or document content
blocks, and any unknown field return `400 invalid_request_error` naming the
field. A client that sends `top_k` and silently gets a different distribution
is worse off than one that gets an error. Chat Completions accepts a few
fields its clients send by default, but only at values that change nothing
(see [Chat Completions contract](#chat-completions-contract)).

## IR endpoint contract

`POST /nerva/v1/generate` takes a `GenerateRequest` plus the model name and
returns a `GenerateResponse` plus the model name, with the IR's field names.
It is Nerva's own API: `harness-core` uses it through
`harness_core::provider::ServerProvider`, and the JSON types are
`inference_server::ir::{IrRequest, IrResponse, ErrorBody}`.

Request:

```json
{
  "model": "Qwen3-0.6B",
  "messages": [
    { "role": "system", "content": "You are concise." },
    { "role": "user", "content": "Name three primes." }
  ],
  "max_tokens": 256,
  "sampling": { "temperature": 0.7, "top_p": 0.9 },
  "stop": ["\n\n"]
}
```

`sampling` (and each of its fields), `stop` and `stream` are optional and
default to the IR defaults (`temperature` 1, `top_p` 1, no stop sequences) and
`stream: false`. `"stream": true` asks for [events](#streaming) instead of the
response below. Unknown fields are
a 400, as in the Messages API.

Tools are optional too: `tools` (`name`, optional `description`, and
`parameters`, a JSON Schema object), a message's `tool_calls` (`id`, `name`,
`arguments` object) and `tool_call_id`, and the `tool` role. Their JSON and
rules are in [tool-use.md](tool-use.md#ir-endpoint-contract); without them a
request means what it always did.

Response (`200`):

```json
{
  "model": "Qwen3-0.6B",
  "message": { "role": "assistant", "content": "2, 3 and 5." },
  "stop_reason": { "type": "end_turn" },
  "usage": { "input_tokens": 24, "output_tokens": 8 }
}
```

`stop_reason` is `{"type": "end_turn"}`, `{"type": "max_tokens"}`,
`{"type": "stop_sequence", "sequence": "..."}` or `{"type": "tool_use"}`, the
last when `message.tool_calls` holds the calls the model made.

Errors:

```json
{ "error": { "type": "invalid_request", "message": "sampling.top_p must be in (0, 1]" } }
```

| Status | `error.type` | When |
|---|---|---|
| 400 | `invalid_request` | Malformed JSON, unknown field, an IR rule broken, `tools` for a model whose chat template has no known tool-call format, the chat template refuses the conversation, prompt plus `max_tokens` exceeds the context length |
| 404 | `not_found` | `model` does not match the loaded model |
| 500 | `internal` | Engine error during generation |

The IR rules are the loosest any API needs: `messages` non-empty, at most one
`system` message and only first, `max_tokens >= 1`, `temperature` finite and
`>= 0`, `0 < top_p <= 1`, no empty stop strings, and the tool rules in
[tool-use.md](tool-use.md#ir-changes). A final `assistant` message is
a prefill, as in the Messages API. Rules of one API, such as the Messages API's
user/assistant alternation and `temperature <= 1`, are not applied.

## Messages API v1 contract

Request:

```http
POST /v1/messages
content-type: application/json
```

```json
{
  "model": "Qwen3-0.6B",
  "max_tokens": 256,
  "system": "You are concise.",
  "messages": [
    { "role": "user", "content": "Name three primes." }
  ],
  "temperature": 0.7,
  "top_p": 0.9,
  "stop_sequences": ["\n\n"]
}
```

Response (`200`):

```json
{
  "id": "msg_01…",
  "type": "message",
  "role": "assistant",
  "model": "Qwen3-0.6B",
  "content": [{ "type": "text", "text": "2, 3 and 5." }],
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": { "input_tokens": 24, "output_tokens": 8 }
}
```

Errors use the Messages API error shape:

```json
{ "type": "error", "error": { "type": "invalid_request_error", "message": "temperature must be in [0, 1]" } }
```

| Status | `error.type` | When |
|---|---|---|
| 400 | `invalid_request_error` | Malformed JSON, unsupported or unknown field, value out of range, invalid conversation, prompt plus `max_tokens` exceeds the context length |
| 404 | `not_found_error` | `model` does not match the loaded model |
| 500 | `api_error` | Engine error during generation |

Validation rules:

- `messages` is non-empty, alternates `user` / `assistant`, and starts with
  `user`.
- If the last message is `assistant`, its text is a prefill: generation
  continues from it, and the response contains only the new text. This is part
  of the Messages API. Like the real API, a prefill cannot end in whitespace.
- `max_tokens >= 1`, `temperature` ∈ [0, 1], `top_p` ∈ (0, 1].
- Content is a string or a list of `text` blocks. Other block types are
  rejected.

## Chat Completions contract

Request:

```http
POST /v1/chat/completions
content-type: application/json
```

```json
{
  "model": "Qwen3-0.6B",
  "messages": [
    { "role": "system", "content": "You are concise." },
    { "role": "user", "content": "Name three primes." }
  ],
  "max_completion_tokens": 256,
  "temperature": 0.7,
  "stop": "\n\n"
}
```

Response (`200`):

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "created": 1766188800,
  "model": "Qwen3-0.6B",
  "choices": [{
    "index": 0,
    "message": { "role": "assistant", "content": "2, 3 and 5." },
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": { "prompt_tokens": 24, "completion_tokens": 8, "total_tokens": 32 }
}
```

Errors use the Chat Completions error shape, with the field named in
`message`:

```json
{ "error": { "message": "temperature must be in [0, 2]", "type": "invalid_request_error", "param": null, "code": null } }
```

| Status | `error.type` | When |
|---|---|---|
| 400 | `invalid_request_error` | Malformed JSON, unsupported or unknown field, value out of range, an IR rule broken, `tools` for a model with no known tool-call format, prompt plus the token limit exceeds the context length |
| 404 | `invalid_request_error`, `code: "model_not_found"` | `model` does not match the loaded model |
| 500 | `server_error` | Engine error during generation |

Validation rules:

- `messages` is non-empty; a `system` or `developer` message may only come
  first (the IR's rule; the API allows more, but the chat templates do not).
  Roles need not alternate. A final `assistant` message is a prefill, as in
  the IR.
- `max_completion_tokens` or its older name `max_tokens`, not both, `>= 1`.
  Without either, the reply may use whatever the context has left after the
  prompt (`Generator::prepare_to_fit`); a given limit must fit, as in the
  other APIs.
- `temperature` ∈ [0, 2], `top_p` ∈ (0, 1], `stop` a string or up to 4
  non-empty strings.
- Content is a string or a list of `text` parts. Other part types, and a
  message's `name`, are rejected.
- An explicit `null` means the same as leaving a field out.

Fields accepted only at values that change nothing, a 400 otherwise:
`n: 1`, `presence_penalty: 0`, `frequency_penalty: 0`, `logprobs: false`,
`tools[].function.strict: false`. `user` and `seed` are accepted and ignored:
the server keeps no per-user state, and seeds each request's sampler itself,
so a `seed` does not make sampling reproducible. `stream_options` is allowed
only with `stream: true`. Every other field (`logit_bias`, `top_logprobs`,
`response_format`, `modalities`, ...) is a 400.

Tool fields map onto the IR as in
[tool-use.md](tool-use.md#chat-completions): `tools[].function` to
`ToolSpec`, assistant `tool_calls` to `ToolCall`, `role: "tool"` to
`Role::Tool`, and `StopReason::ToolUse` to `finish_reason: "tool_calls"`.

## Streaming

With `"stream": true` either endpoint answers `200` with
`content-type: text/event-stream`. Each event has an `event:` name and one
`data:` line of JSON whose `type` repeats the name.

A request that fails before generation starts (bad JSON, wrong model, an
API or IR rule, the template refusing the conversation, too long for the
context) still gets the endpoint's JSON error and status, not a stream:
`Generator::prepare` does all those checks before the stream opens, and
`Generator::run` then generates. If the engine fails after the stream
started, the stream ends with an `error` event in the endpoint's error shape.

Generation runs on a blocking thread that sends events to the response
through a small bounded channel. Text is sent as soon as it is complete
UTF-8, except text that could be the start of a stop sequence: it is held
back until it is known not to be, so no part of a stop sequence is ever
sent. Joining the deltas gives exactly the non-streamed reply; the
non-streaming path is the same `run` with the events collected.

Messages API events, as in the real API:

```text
event: message_start
data: {"type":"message_start","message":{"id":"msg_…","type":"message","role":"assistant","model":"Qwen3-0.6B","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":24,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"2, 3"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":8}}

event: message_stop
data: {"type":"message_stop"}
```

The text block is opened by the first text, so a reply with no text has no
block, as in the non-streaming response. A failure mid-stream is
`event: error` with `{"type":"error","error":{"type":"api_error",...}}`.
No `ping` events are sent.

Chat Completions events have no `event:` name, only `data:`, as in the real
API. The first chunk carries the role, each text delta one chunk, each tool
call one chunk, then a chunk with `finish_reason`, and the stream ends with
`data: [DONE]`:

```text
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1766188800,"model":"Qwen3-0.6B","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1766188800,"model":"Qwen3-0.6B","choices":[{"index":0,"delta":{"content":"2, 3"},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1766188800,"model":"Qwen3-0.6B","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}

data: [DONE]
```

With `stream_options: {"include_usage": true}` every chunk has
`"usage": null`, and one more chunk with `"choices": []` and the `usage`
comes before `[DONE]`. A failure mid-stream is
`data: {"error":{"message":"...","type":"server_error","param":null,"code":null}}`,
with no `[DONE]`.

IR endpoint events (`inference_server::ir::StreamEventJson`):

```text
event: text_delta
data: {"type":"text_delta","text":"2, 3"}

event: stop
data: {"type":"stop","stop_reason":{"type":"end_turn"},"usage":{"input_tokens":24,"output_tokens":8}}
```

A reply with tool calls sends one `tool_call` event per call between the text
and `stop` (see [tool-use.md](tool-use.md#ir-endpoint-contract)). A failure
mid-stream is `event: error` with
`{"type":"error","error":{"type":"internal","message":"..."}}`.
`harness_core::provider::ServerProvider::generate_stream` reads this stream.

## Chat template

The model expects its own prompt format, which it ships as a Jinja template
written for Hugging Face `transformers`. `inference::ChatTemplate` reads it from
the metadata key `tokenizer.chat_template` (`nerva-server --chat-template`
gives a file instead) and renders it with `minijinja`, set up
the way `transformers` sets up Jinja: `trim_blocks` and `lstrip_blocks`, Python
string methods (`strip`, `split`, `startswith`, ...), loop controls, macros,
`tojson` (written as Python's `json.dumps` writes it, without minijinja's HTML
escapes) and `raise_exception`. The `transformers`-only `{% generation %}` block
(LFM3 uses it) renders its body unchanged. The template gets `messages` (`role` and `content`,
plus `tool_calls` and `tool_call_id` when a message has them), `tools` when the
request has any (see [tool-use.md](tool-use.md#chat-template)),
`add_generation_prompt`, `bos_token`, `eos_token` (texts of the GGUF's BOS and
EOS ids) and `enable_thinking=false`, so Qwen3 answers in plain text. For
Qwen3 the prompt is:

```text
<|im_start|>system
You are concise.<|im_end|>
<|im_start|>user
Name three primes.<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- The empty `<think>` block is what Qwen3's template writes when thinking is
  disabled. Mapping thinking output to Messages `thinking` blocks is later
  work.
- An assistant prefill is handled like `transformers`' `continue_final_message`:
  the conversation is rendered with the prefill as the last message and cut
  right after its (whitespace-trimmed) text.
- A model file without `tokenizer.chat_template` is refused at startup unless
  `--chat-template` is given. The
  template is compiled at startup, so syntax errors show then too; an error
  the template raises for a conversation is a 400.
- Generation stops at the EOS token the model file declares
  (`ModelInfo::eos_token`), and at `<|im_end|>` or `<|endoftext|>`
  (`StopReason::EndTurn`). The named tokens' ids come from the tokenizer, not
  hard-coded numbers; a model whose reply ends with some other token stops on
  its own EOS id.

## Inference-side work

S0 adds the modules that [inference.md](inference.md#module-layout) already
lists, scoped to what the server needs:

- **`tokenizer`**: wraps the `tokenizers` crate and loads the model's
  `tokenizer.json`. Encodes the rendered prompt, including special tokens, and
  decodes output. Looks up special token ids by name.
- **`sampler`**: temperature and top-p over a logits vector. Temperature 0 is
  argmax. Top-p sorts by probability and keeps the smallest prefix whose mass
  reaches `top_p`. Takes an explicit seeded RNG so tests are deterministic.
  A small in-crate PRNG is enough; no `rand` dependency.
- **`engine`**: one sequence at a time. Prefills the prompt into a `Cache`,
  then decodes one token per step until a stop token id, `max_tokens` or the
  cache capacity. Calls a per-token callback, which the server uses to check
  stop sequences now and to stream in S2. Returns the generated ids, the stop
  cause and token counts.

Stop *sequences* (text) are checked in the server, on decoded text, because
they can span token boundaries. Stop *token ids* are checked in the engine.

## Concurrency

The server loads one `Model` at startup and shares it. The engine serves one
sequence at a time, so requests are serialized with a mutex and each
generation runs in `tokio::task::spawn_blocking`, keeping the async runtime
free to accept connections and return errors. A queued request simply waits.
A streamed request is cancelled when its client disconnects: the response
body, and with it the channel's receiver, is dropped, the generating thread's
next send fails, and the engine stops. A non-streamed request is finished
anyway.

## Dependencies

| Crate | Where | Why |
|---|---|---|
| `tokenizers` | `inference` | BPE tokenizer, already planned in [inference.md](inference.md#dependencies) |
| `tokio` | `inference-server` | Async runtime for the HTTP server |
| `axum` | `inference-server` | HTTP routing and JSON extraction; small and built on `tokio`/`hyper` |
| `serde`, `serde_json` | `inference-server` | API request and response types |
| `reqwest` | `harness-core` | HTTP client for the IR endpoint. No default features: no TLS (the server is local), only JSON bodies; async on `tokio` like the server |
| `futures-util` | `inference-server` | `stream::unfold` turns the event channel into the `Stream` axum's `Sse` response takes; already in the tree through axum |
| `minijinja`, `minijinja-contrib` | `inference` | Render the model's Jinja chat template; `contrib` adds the Python string methods Hugging Face templates call |

All are added to `[workspace.dependencies]` in the PR that first uses them.

## Testing

Following the repository rules (deterministic, no network, no real weights in
CI):

- **IR wire format**: JSON ↔ IR round trips; IR validation rules.
- **Adapters**: JSON → IR for valid requests; every validation rule and
  unsupported field produces the right error; IR → JSON matches the API's
  response shape.
- **Template** (in `inference`): Qwen3's real template (copied into
  `crates/inference/tests/`) gives golden strings for system / no
  system / multi-turn / assistant prefill; a small template in another style
  checks `bos_token`, `raise_exception` and whitespace control.
- **Sampler**: same seed gives same tokens; temperature 0 equals argmax; a
  very small `top_p` equals argmax; probabilities outside the nucleus are never
  picked.
- **Engine**: runs on the tiny fixture model in `crates/inference/tests/fixtures`
  and stops at `max_tokens` and at a given stop id.
- **Harness provider** (in `harness-core`): `ServerProvider` against a real
  server on loopback with the tiny fixture model: a greedy reply, 404 and 400
  errors, and an unreachable server.
- **Streaming**: on the fixture model, the Messages event sequence is exactly
  the API's and its deltas join to the non-streamed reply, and so do the Chat
  Completions chunks; a stop sequence is
  never streamed; errors before the stream are JSON; the IR stream matches
  the IR response; breaking out of `run` sends no `Stop`; `generate_stream`
  matches `generate` over loopback.
- **End to end**: with a real Qwen3-0.6B, behind `#[ignore]`, sends a request
  through the router and checks the response shape, `stop_reason` and `usage`.

## Milestones

Each milestone lands as a series of small PRs.

| Milestone | Crate | Scope | Done when |
|---|---|---|---|
| **S0: generation in `inference`** | `inference` | `tokenizer` (wrap `tokenizers`, load `tokenizer.json`); `sampler` (greedy, temperature, top-p, seeded RNG); `engine` (prefill + decode loop, `max_tokens`, stop token ids, per-token callback) | Sampler is deterministic with a seed, temperature 0 = argmax, tiny `top_p` = argmax; the engine runs on the tiny fixture model in CI; an ignored test generates text with a real Qwen3-0.6B |
| **S1: Messages API, non-streaming** | `inference-server` (new) | Crate and `nerva-server` binary; IR types; the model's Jinja chat template (non-thinking); `POST /v1/messages` with `model`, `system`, `messages`, `max_tokens`, `temperature`, `top_p`, `stop_sequences`; Messages error format; unsupported fields return 400 | Adapter, IR and template tests pass; `curl` against a local Qwen3-0.6B returns a valid Messages response with the right `stop_reason` and `usage`; AGENTS.md and architecture.md updated for the new crate |
| **S1.5: IR endpoint** | `inference-server`, `harness-core` | `POST /nerva/v1/generate` with the IR as JSON (`ir` module: wire types, IR validation); `harness_core::provider::ServerProvider`, an HTTP client for it; `harness-core -> inference-server` replaces the planned `harness-core -> inference` edge | IR round-trip and validation tests pass; the endpoint and the Messages API give the same reply at temperature 0; `ServerProvider` generates against a server on the fixture model |
| **S2: Messages streaming** | `inference-server`, `harness-core`, `cli` | `stream: true` over SSE (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`); incremental detokenization from the engine callback; cancel on client disconnect; the IR endpoint streams `StreamEvent`s the same way, for `harness-core`; `ServerProvider::generate_stream` and `Session::send_streaming`; the `nerva` REPL prints replies as they stream | Streamed text concatenates to the non-streamed result at temperature 0; the event sequence matches the Messages API |
| **S3: Chat Completions** ([#91](https://github.com/xinlifoobar/nerva/issues/91)) (done) | `inference-server` | `POST /v1/chat/completions` adapter onto the same IR, non-streaming and streaming (`chat.completion.chunk`), with tool calls. | The same conversation through both endpoints yields identical tokens at temperature 0; field mapping tests pass |
| **Later** | — | Thinking blocks, image content, `top_k`, multiple loaded models ([#99](https://github.com/xinlifoobar/nerva/issues/99)), authentication | Scheduled when there is a need |
