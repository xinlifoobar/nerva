# Inference server design

> **Status:** S0 and S1 are implemented: the `inference` crate generates text,
> and `inference-server` serves `POST /v1/messages` without streaming.
> Streaming (S2) and Chat Completions (S3) are next. See
> [Milestones](#milestones).

This document describes `inference-server`: an HTTP service that exposes the
local [`inference`](inference.md) engine through two widely used LLM APIs, the
Anthropic-style **Messages API** (`POST /v1/messages`) and the OpenAI-style
**Chat Completions API** (`POST /v1/chat/completions`). Both APIs are
translated to and from one internal representation (IR), so the generation
path is written once and each API is a thin adapter.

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

The server is a new crate, `crates/inference-server`, with a library and a
binary named `nerva-server`. It depends only on `inference`, and no other
Nerva crate depends on it.

```text
   ┌──────────────────┐        ┌──────────────────┐
   │       cli        │        │ inference-server │  (binary: nerva-server)
   └───┬──────────┬───┘        └────────┬─────────┘
       ▼          │                     │
 harness-plugin   │                     │
       ▼          ▼                     │
   ┌──────────────────┐                 │
   │   harness-core   │                 │
   └───┬──────────┬───┘                 │
       ▼          ▼                     ▼
 agent-sandbox  ┌────────────────────────────┐
                │         inference          │
                └────────────────────────────┘
```

Why a separate crate:

- **Not inside `inference`.** `inference` is a leaf engine that takes tokens
  and returns tokens. An HTTP stack (`tokio`, `axum`, `serde`) and API
  formats would make it heavier for every user of the engine, including
  `harness-core`.
- **Not inside `harness-core` or `cli`.** Serving raw model inference is not
  agent logic: there are no tools, sessions or plans. The server must also run
  without the harness. `cli` reaches inference only through `harness-core`
  (architecture rule 3), so a `nerva serve` subcommand would not fit either.

How work is split between the two crates:

| Concern | Crate | Why |
|---|---|---|
| Tokenizer, sampler, generate loop, stop token ids | `inference` | Already planned there (`tokenizer`, `sampler`, `engine` in [inference.md](inference.md#module-layout)). Token in, token out |
| Chat template | `inference` (`chat_template`) | The prompt format is part of the model, like its tokenizer, and stored in the same file |
| IR: `Message`, `Role`, `GenerateRequest`, `GenerateResponse`, `StopReason`, `Usage` | `inference` (`chat`) | Not tied to any API. `harness-core` uses the same types for local and remote models, and it depends on `inference` already, so no extra crate is needed |
| API adapters, HTTP, stop-sequence matching, the request lock | `inference-server` | They are about serving one API request: field names, value ranges, status codes |

## Request flow

```text
HTTP JSON
  │  adapter: messages (S1) | chat (S3)   parse + validate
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
value ranges, which fields are allowed) happens in its adapter. Everything after
the IR is shared.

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

Streaming (S2) adds one more type. Both APIs' event streams are rendered from
it:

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
| `system` (top-level string or text blocks) | `Message { role: System }`, first | `messages[]` with `role: "system"` (or `"developer"`) |
| `messages[]` `role: user/assistant` | `Message { role: User/Assistant }` | `messages[]` `role: user/assistant` |
| `content`: string or `[{type:"text"}]` | `content: String` (blocks joined) | `content`: string or `[{type:"text"}]` |
| `max_tokens` (required) | `max_tokens` | `max_completion_tokens` / `max_tokens` (optional; default up to context limit) |
| `temperature` ∈ [0, 1] | `sampling.temperature` | `temperature` ∈ [0, 2] |
| `top_p` | `sampling.top_p` | `top_p` |
| `stop_sequences` | `stop` | `stop` (string or array) |
| `stream` | S2: `StreamEvent` | `stream` |
| `stop_reason`: `end_turn` / `max_tokens` / `stop_sequence` | `StopReason::EndTurn / MaxTokens / StopSequence` | `finish_reason`: `stop` / `length` / `stop` |
| `stop_sequence` (matched text or null) | `StopSequence(s)` | not reported |
| `usage.input_tokens` / `output_tokens` | `Usage` | `usage.prompt_tokens` / `completion_tokens` / `total_tokens` |
| `id: "msg_…"`, `type: "message"`, `role: "assistant"` | added by the adapter | `id: "chatcmpl-…"`, `object: "chat.completion"`, `choices[0]` |

The `model` field in a request must match the name of the loaded model (from
the command line, defaulting to the GGUF file stem), and is echoed back in the
response.

**Unsupported fields are errors, not ignored.** In v1, `tools`, `tool_choice`,
`top_k`, `thinking`, `metadata`, `stream: true`, image or document content
blocks, and any unknown field return `400 invalid_request_error` naming the
field. A client that sends `top_k` and silently gets a different distribution
is worse off than one that gets an error.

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

## Chat template

The model expects its own prompt format, which it ships as a Jinja template
written for Hugging Face `transformers`. `inference::ChatTemplate` reads it from
the metadata key `tokenizer.chat_template` (`nerva-server --chat-template`
gives a file instead) and renders it with `minijinja`, set up
the way `transformers` sets up Jinja: `trim_blocks` and `lstrip_blocks`, Python
string methods (`strip`, `split`, `startswith`, ...), loop controls, macros,
`tojson` and `raise_exception`. The `transformers`-only `{% generation %}` block
(LFM3 uses it) renders its body unchanged. The template gets `messages` (`role` and `content`),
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
A request whose client disconnects is finished anyway in v1; cancellation is
added with streaming.

## Dependencies

| Crate | Where | Why |
|---|---|---|
| `tokenizers` | `inference` | BPE tokenizer, already planned in [inference.md](inference.md#dependencies) |
| `tokio` | `inference-server` | Async runtime for the HTTP server |
| `axum` | `inference-server` | HTTP routing and JSON extraction; small and built on `tokio`/`hyper` |
| `serde`, `serde_json` | `inference-server` | API request and response types |
| `minijinja`, `minijinja-contrib` | `inference` | Render the model's Jinja chat template; `contrib` adds the Python string methods Hugging Face templates call |

All are added to `[workspace.dependencies]` in the PR that first uses them.

## Testing

Following the repository rules (deterministic, no network, no real weights in
CI):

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
- **End to end**: with a real Qwen3-0.6B, behind `#[ignore]`, sends a request
  through the router and checks the response shape, `stop_reason` and `usage`.

## Milestones

Each milestone lands as a series of small PRs.

| Milestone | Crate | Scope | Done when |
|---|---|---|---|
| **S0: generation in `inference`** | `inference` | `tokenizer` (wrap `tokenizers`, load `tokenizer.json`); `sampler` (greedy, temperature, top-p, seeded RNG); `engine` (prefill + decode loop, `max_tokens`, stop token ids, per-token callback) | Sampler is deterministic with a seed, temperature 0 = argmax, tiny `top_p` = argmax; the engine runs on the tiny fixture model in CI; an ignored test generates text with a real Qwen3-0.6B |
| **S1: Messages API, non-streaming** | `inference-server` (new) | Crate and `nerva-server` binary; IR types; the model's Jinja chat template (non-thinking); `POST /v1/messages` with `model`, `system`, `messages`, `max_tokens`, `temperature`, `top_p`, `stop_sequences`; Messages error format; unsupported fields return 400 | Adapter, IR and template tests pass; `curl` against a local Qwen3-0.6B returns a valid Messages response with the right `stop_reason` and `usage`; AGENTS.md and architecture.md updated for the new crate |
| **S2: Messages streaming** | `inference-server` | `stream: true` over SSE (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`); incremental detokenization from the engine callback; cancel on client disconnect | Streamed text concatenates to the non-streamed result at temperature 0; the event sequence matches the Messages API |
| **S3: Chat Completions** | `inference-server` | `POST /v1/chat/completions` adapter onto the same IR, non-streaming and streaming (`chat.completion.chunk`) | The same conversation through both endpoints yields identical tokens at temperature 0; field mapping tests pass |
| **Later** | — | Tool use, thinking blocks, image content, `top_k`, multiple loaded models, authentication | Scheduled when there is a need |
