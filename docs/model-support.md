# Model support design

> **Status:** A0, A1 and A2 are done: Qwen3 and LFM3 run behind the `Model`
> trait, with a shared `Cache` (`Full`, `Sliding` and `Conv` layers). The tiny
> LFM3 model matches `transformers` and llama.cpp in CI. A1 and A2 landed as
> one PR. A3 is done except its ignored tests on the real model:
> `nerva-server` serves LFM3-1.7B, rendering its chat template and stopping on
> the EOS id the file declares. See [Milestones](#milestones).

This document describes how the [`inference`](inference.md) crate supports more
than one model architecture. The first architecture after Qwen3 is **LFM3**
([LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)), a hybrid of
short convolutions, full attention and sliding-window attention. It covers how
other engines organise this, the abstractions we adopt, the LFM3 model itself
and the milestones.

## Goals and non-goals

Goals:

- Load and run LFM3-1.7B on the CPU, with logits that match `transformers` and
  llama.cpp, as Qwen3 does today.
- Put the parts every architecture needs (loading, the cache, attention, norms,
  the FFN) behind shared code, so that the next architecture adds only what is
  new about it.
- Keep Qwen3's output bit-for-bit unchanged.

Non-goals:

- Supporting many architectures at once. We add them one at a time, each with
  a reason.
- Formats other than GGUF, and a tensor-name mapper between formats.
- K-quants (`Q4_K`, `Q5_K`, `Q6_K`) and NVFP4. They are a separate milestone.
- Serving several models from one process. See
  [Serving several models](#serving-several-models).
- Parsing tool calls out of the model's output.

## Background: how other engines do it

All four were read from their upstream main branches on 2026-11-29.

| | llama.cpp | vLLM | mistral.rs | candle |
|---|---|---|---|---|
| Architecture id | `enum llm_arch` from GGUF `general.architecture`; the factory `llama_model_mapping` is a `switch` | HF `architectures[0]` mapped to `(module, class)` in `registry.py`, imported lazily | `macro_rules! normal_architectures` generates an enum; a GGUF schema table per arch | None; each example program `match`es a CLI enum |
| Model code | One `llama_model_base` subclass per arch: `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` | One `nn.Module` per arch, implementing the minimal `VllmModel` protocol | `trait NormalModel`, used as `Box<dyn NormalModel>`, built by a `NormalModelLoader` | One concrete `ModelWeights` per file, with no shared trait |
| Hyperparameters | One flat `llama_hparams` with per-layer arrays (`n_head_kv(il)`, `is_swa(il)`, `is_recr(il)`) | HF config; each layer reads `layer_types[i]` | serde config; GGUF metadata is rebuilt into an HF-style config | Read ad hoc in each file |
| Shared blocks | `build_norm`, `build_attn`, `build_ffn`, `build_rope` on `llm_graph_context` | Shared layer classes (`Attention`, `RMSNorm`, `ShortConv`) | Shared layers module | Partly shared; RoPE and MLP are copied per file |
| Per-layer state | `llama_memory_i`, with `kv_cache`, `memory_recurrent`, `memory_hybrid`, `memory_hybrid_iswa` and more; `create_memory` picks one | Each layer reports a cache spec (`AttentionSpec`, `MambaSpec`); sliding window is an allocation policy, not a layout | `enum HybridLayerCache { Attention(KvCache), Recurrent(..) }`; `KvCache::Rotating` for sliding window | `Option<Tensor>` fields inside layers |
| Layer kinds in one model | Branch on `is_recr(il)` | One decoder layer holds either attention or short conv | `enum LayerImpl { Attention, Conv }` | `enum LayerKind { Attention, ShortConv }` |
| Several models | `llama-server` router mode: one instance per model, routed by the request's `model`, LRU-unloaded | One base model per process; LoRA adapters switch per request | One engine thread per model in a `HashMap` | Not handled |

Each project's own code shows where its structure hurts:

- **llama.cpp**: adding an architecture means editing switches in many files
  (the enum, the factory, `llm_arch_is_hybrid`, `create_memory`, the rope
  type, the vocabulary and template string chains). `llama_hparams` carries
  fields that only one architecture uses, and each mix of attention variant
  and recurrent state became its own memory class.
- **mistral.rs**: `NormalModel` and `Pipeline` grew mixin supertraits and
  default methods that return "unsupported". The top-level `EitherCache` has
  accessors that panic, and LFM3's sliding-window layers are patched into the
  cache after it is built. It deleted its separate GGUF model copies (PR
  #2365) so that each architecture has one implementation.
- **candle**: cache state kept inside the layers ties a model to one sequence,
  and the GGUF and safetensors versions of a model are separate files.

## Model trait and loading

The project rule is no trait without two real implementations. Qwen3 and LFM3
are two, and the traits below are planned for the architectures after them.
Anything that has no two users yet is a documented extension point, not code.

A model is used through `Arc<dyn Model>`, so `nerva-server` and `generate`
pick the architecture at run time from the file:

```rust
pub trait Model: Send + Sync {
    /// Architecture name, vocabulary size, context length, EOS ids.
    fn info(&self) -> &ModelInfo;
    /// What each layer keeps per sequence.
    fn cache_specs(&self) -> &[LayerCacheSpec];
    /// An empty cache for `capacity` tokens.
    fn new_cache(&self, capacity: usize) -> Cache {
        Cache::new(self.cache_specs(), capacity)
    }
    /// Buffers for one `forward` over at most `max_positions` positions.
    fn new_scratch(&self, max_positions: usize) -> Scratch;
    /// The token at `cache.len()`: its logits, and the cache advanced by one.
    fn step(&self, token: u32, cache: &mut Cache, s: &mut Scratch, logits: &mut [f32]);
    /// Logits of every position of `tokens`, continuing after the tokens
    /// already in `cache`. Nothing is added to the cache on error.
    /// Provided: it drives `step`.
    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>> { /* ... */ }
}

pub fn load(src: &impl ModelSource) -> Result<Arc<dyn Model>>;
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>>;
```

- **The trait is what callers use today**: `Engine` calls `forward` and needs
  the vocabulary size; `nerva-server`, `generate` and the tests load a model.
  Later capabilities, such as batched prefill or MoE routing traces, each get
  a small trait of their own rather than default methods on `Model`.
- **`forward` is provided, not reimplemented**: an architecture writes
  `new_scratch` and `step`; `forward` drives them, so the rules a forward pass
  obeys — reject tokens past the vocabulary, `cache.reserve` before any layer
  runs so a failure leaves the cache untouched, run the steps inside one
  `rayon::scope` — are written once and a new architecture inherits them.
- **`Scratch` is one concrete type, so `Model` stays dyn-compatible**: an
  associated scratch type would stop `Model` being usable as `Arc<dyn Model>`,
  which is the whole point of it. The cost is that `Scratch` names the buffers
  of every architecture; `new` allocates only the ones every architecture uses,
  and the mixer buffers are opt-in through `with_head_gate` and
  `with_short_conv`, so Qwen3 allocates nothing for LFM3's convolutions. When a
  third architecture needs a buffer of its own it is added the same way. Its
  fields are the crate's own, so `Model` is implementable only here — which
  matches `load` being the registry of architectures.
- **`load` is the registry**: it matches on `general.architecture` (`"qwen3"`,
  `"lfm3"`) and calls that architecture's constructor; any other value is
  `Error::UnsupportedArchitecture`. It is a function, not a trait method,
  because constructors are not object-safe and `ModelSource` has generic
  methods.
- **One implementation per architecture**: each reads GGUF tensor names
  directly. GGUF is our only format, so there is no name mapper and no second
  copy of a model.

## Module layout

| Module | Responsibility |
|---|---|
| `models` | The `Model` trait with its provided `forward`, `ModelInfo`, `Scratch`, `load` and `load_file` |
| `models::meta` | `Meta`, the metadata reader shared by architectures: key prefixing and the checks every config repeats |
| `models::qwen3` | `Qwen3Config` and `Qwen3`, today's `config` and `model` modules |
| `models::qwen3moe` | `Qwen3MoeConfig` and `Qwen3Moe`: Qwen3's layers with `moe::MoeFfn` in place of the feed-forward |
| `models::lfm3` | `Lfm3Config` and `Lfm3`; a layer's mixer is `enum Mixer { Attention, ShortConv }` |
| `layers` | Blocks the architectures call: `Attn` (QK norm, NEOX RoPE, attention over the cache, output projection), `Ffn` (SwiGLU), short conv, per-head output gate, norm helpers. A block takes a normed input and writes an output; the residual stream stays the model's |
| `load` | Names and shapes: reading a weight the model asks for out of a `ModelSource` |
| `cache` | `Cache` and `LayerCacheSpec`. Replaces `kv_cache` |

Each architecture owns its config and its layer loop, as in llama.cpp's
per-architecture hooks. The math lives in `layers`, the counterpart of
`build_attn` and `build_ffn`. Inside one model a layer's kind is an enum that
the loop matches, not a `dyn Layer`; mistral.rs and candle both landed there.

Two architectures share a block only where they are the same block. Qwen3-MoE
is Qwen3 with its feed-forward replaced, and llama.cpp writes that as a second
file with the attention copied; here the two loops instead call one
`layers::Attn`, because every line of them but the feed-forward was
identical. LFM3 keeps its own attention: it gates each head, attends over a
window, and rotates with frequency factors, so there is nothing to share yet.

## Cache

The model declares what each layer keeps, and one shared `Cache` allocates and
manages it:

```rust
pub enum LayerCacheSpec {
    /// Keys and values of every position.
    Full { kv_heads: usize, head_dim: usize },
    /// Keys and values; attention reads only the last `window` positions.
    Sliding { kv_heads: usize, head_dim: usize, window: usize },
    /// The last `kernel - 1` inputs of a causal depthwise convolution.
    Conv { channels: usize, kernel: usize },
}
```

- **Shared rules**: `Cache` holds one state per layer and implements `len`,
  `capacity`, `clear`, and the guarantee that a failed `forward` adds nothing,
  in one place. Every model gets them, and they are tested once.
- **Per model**: Qwen3 declares one `Full` per layer. LFM3 declares 13 `Conv`,
  6 `Full` and 5 `Sliding`.
- **Sliding**: stores every position like `Full` at first and only bounds what
  attention reads. A ring buffer of `window` slots is a later memory
  optimisation behind the same spec.
- **Conv**: stores `channels × (kernel - 1)` floats, whatever the context
  length.
- **A model's own state**: `new_cache` has a default, so a model can still
  build its cache another way. A future kind of state that the shared specs
  cannot describe (an SSM state, a compressed MLA cache) becomes a new shared
  variant if more than one model could use it. If it belongs to one model, it
  becomes a `LayerCacheSpec::Custom` layer whose state sits behind a small
  `LayerState` trait (`clear`, `len`) that the model creates and reads itself.
  `Custom` and `LayerState` are not written until a model needs them.

## Model info and generation defaults

`ModelInfo` is plain data, read from GGUF when the model loads.

- **The EOS id** comes from `tokenizer.ggml.eos_token_id`, as
  `ModelInfo::eos_token`; it is `Option`, since the test fixtures carry no
  tokenizer metadata. `nerva-server` and `generate` stop on it as well as on
  the named tokens they stop on today (`<|im_end|>`, `<|endoftext|>`), so a new
  model does not need its stop token added to a list. Read once in
  `models::mod`, not per architecture: the token belongs to the tokenizer, not
  to the layers.
- **Sampling defaults** from `general.sampling.*` are recorded. LFM3 ships
  `temp 0.1`, `top_k 50` and `penalty_repeat 1.1`. The sampler has no top-k or
  repetition penalty yet; adding them is a separate change.

## Chat template

- **The `generation` tag**: LFM3's template wraps the assistant turn in
  `{%- generation -%}…{%- endgeneration -%}`, a `transformers` extension that
  `minijinja` rejects. `ChatTemplate` rewrites them as `{%- if true -%}…{%- endif -%}`
  before it compiles the template, which keeps their whitespace control. The
  template also defines macros, so `minijinja`'s `macros` feature is on.
- **Thinking**: the template already honours `enable_thinking=false`, which we
  pass today.
- **Tool calls**: LFM3 writes them as XML (`<tool_call><function=NAME>
  <parameter=K>…`), which `inference::tool_call` parses
  (`ToolCallFormat::XmlFunction`); see
  [tool-use.md](tool-use.md#parsing-tool-calls).

## LFM3-1.7B

From the model's `config.json`, the `transformers` `lfm3` model and the GGUF
header of `LiquidAI/LFM3-1.7B-GGUF`. llama.cpp's `src/models/lfm3.cpp`
implements the same model.

| Property | Value |
|---|---|
| Size | 1.73B parameters, 24 layers, hidden 2048, FFN 7680, vocabulary 128 000 |
| Layers | 13 short conv; full attention at 2, 6, 10, 14, 18, 22; sliding-window attention at 4, 8, 12, 16, 20 |
| Attention | 16 query heads, 4 KV heads, head size 128, RMSNorm on Q and K before RoPE, NEOX RoPE |
| Full attention | θ = 1e6, partial RoPE: only the first 32 of 64 frequency pairs rotate |
| Sliding attention | θ = 1e4, all pairs rotate, window 256 |
| Output gate | `sigmoid(attn_gate · x)` gives one scalar per head, which scales that head's output before `attn_output` |
| Short conv | `in_proj` splits into B, C, x; `y = causal_depthwise_conv(B ⊙ x)` with 7 taps, no bias, no activation; then `out_proj(C ⊙ y)` |
| Norms | RMSNorm (weight used as is, ε = 1e-5) before and after both the mixer and the FFN; final `output_norm` |
| Output | Tied to the token embeddings, no scaling |
| Context | 262 144 tokens |
| Chat | ChatML, thinking on by default; the template writes the BOS token itself |
| Licence | LFM Open License v1.0 |

One layer, where the mixer is attention or short conv:

```text
h   = x + post_attention_norm(mixer(attn_norm(x)))
out = h + post_ffw_norm(ffn_down(silu(ffn_gate · n) ⊙ (ffn_up · n))),  n = ffn_norm(h)
```

GGUF metadata and tensors (architecture `lfm3`):

```text
lfm3.attention.head_count_kv           per-layer array; 0 marks a conv layer
lfm3.attention.sliding_window_pattern  per-layer bool array
lfm3.attention.sliding_window          256
lfm3.rope.freq_base, freq_base_swa     1e6, 1e4
lfm3.shortconv.l_cache                 7
rope_freqs.weight                      [64] F32: 32 × 1.0, then 32 × 1e30
blk.N.{attn_norm, post_attention_norm, ffn_norm, post_ffw_norm}.weight
blk.N.{ffn_gate, ffn_up, ffn_down}.weight
blk.N.shortconv.{conv, in_proj, out_proj}.weight        conv is [7, 2048] F32
blk.N.{attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, attn_gate}.weight
```

Partial RoPE is stored as a tensor, not as metadata. llama.cpp divides each
rotation angle by `rope_freqs[i]`, so a factor of 1e30 means "do not rotate".
We read the tensor the same way instead of hard-coding the 50% split.

### What the code lacked before A1

A1 and A2 closed these gaps, except the chat template (A3) and the published
GGUFs (K-quants, a later milestone).

- **Metadata**: `weights` converts only scalar values; LFM3 needs integer and
  bool arrays.
- **RoPE**: `ops::cpu::rope_neox` rotates every pair with one θ; LFM3 needs
  frequency factors and a θ per layer.
- **Kernels**: `sigmoid`, the 7-tap causal conv, and window bounds in attention.
- **Tensor loading**: only 1-D tensors load as plain float vectors; the conv
  weight is 2-D F32.
- **Chat template**: the `generation` tag, see [Chat template](#chat-template).
- **Reference script**: `scripts/inference/reference_logits.py` builds only
  Qwen3 models, and quantises every 2-D tensor. The conv weight's rows of 7
  do not split into 32-element blocks, so it must stay F32.
- **Published GGUFs**: only `BF16`, `F16` and `Q8_0` load as they are. The
  others use K-quants or NVFP4; even `QAD-Q4_0` stores its embedding as `Q6_K`.

## Serving several models

One `nerva-server` process serves one model; `--name` sets the name it answers
to. llama.cpp and vLLM also run one model per instance, and mistral.rs's
multi-model mode is one engine per model. Serving several models at once is a
router that starts, stops and forwards to such instances. It sits above
`inference`, as a router mode of `inference-server` or in `harness-core`,
which already reaches every model through an `inference-server` endpoint
(`ServerProvider`) and can hold one per model.

## Testing

Following the repository rules (deterministic, no network, no real weights in
CI), and the [reference checks](inference.md#reference-checks) Qwen3 already
has:

- **Qwen3 regression**: every existing Qwen3 fixture and server test passes
  unchanged after A0.
- **Building blocks**: RoPE with frequency factors, the short conv, the
  sliding-window bound and the output gate each have a unit test against a
  scalar reference.
- **Tiny LFM3**: `reference_logits.py` gets an LFM3 `tiny` mode, a random model
  with conv, full and sliding layers whose conv weight stays F32.
  `tests/lfm3_tiny.rs` checks its logits against `transformers` and its `Q8_0`
  and `Q4_0` copies against llama.cpp. This needs `transformers` 5.24.1, the
  first release with native `lfm3`; the Qwen3 fixtures are regenerated in the
  same PR. The pinned llama.cpp commit already has `lfm3`.
- **Real model**: LFM3-1.7B as our own `BF16` conversion and
  `llama-quantize --pure` copies, behind `#[ignore]`.

## Milestones

Each milestone lands as one PR.

| Milestone | Scope | Done when |
|---|---|---|
| **A0: `Model` trait** | `Model`, `load`, `Cache` with `LayerCacheSpec`, `layers`; Qwen3 behind the trait; `Engine`, `nerva-server`, `generate` and the tests use `Arc<dyn Model>` | All Qwen3 fixtures and server tests pass unchanged |
| **A1: LFM3 building blocks** | Array metadata, RoPE frequency factors, `sigmoid`, short conv, sliding-window bounds, output gate, sandwich norms | Each block matches its scalar reference in unit tests |
| **A2: LFM3 model** | `models::lfm3`; `transformers` 5.24.1 and regenerated Qwen3 fixtures; LFM3 `tiny` mode and `lfm3_tiny.rs` | The tiny model matches `transformers`, and its quantised copies match llama.cpp, in CI |
| **A3: LFM3-1.7B** | Chat-template tag removal, EOS ids from GGUF, `nerva-server` serving it | Ignored tests pass on the real model; `curl` against `nerva-server` returns a valid Messages response |
| **Later** ([#99](https://github.com/xinlifoobar/nerva/issues/99)) | K-quant kernels, a ring buffer for sliding-window layers, top-k and repetition penalty, a multi-model router | Scheduled when there is a need |
