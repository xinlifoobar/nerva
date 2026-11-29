# Supporting several model architectures

> **Status:** design. Nothing here is implemented yet. The first new
> architecture is **LFM3**
> ([LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)), after
> Qwen3.

So far `inference` runs Qwen3 dense models only. This document sets out how
the crate supports more than one architecture. It covers what llama.cpp,
vLLM, mistral.rs and candle do, the abstractions we adopt, the LFM3 model in
detail, and the PRs that get us there.

## How other engines do it

All four were read from their upstream main branches on 2026-11-29.

| | llama.cpp | vLLM | mistral.rs | candle |
|---|---|---|---|---|
| Architecture id | `enum llm_arch` from GGUF `general.architecture`; the factory `llama_model_mapping` is a `switch` | HF `architectures[0]` mapped to `(module, class)` in `registry.py`, imported lazily | `macro_rules! normal_architectures` generates an enum; a GGUF schema table per arch | None. Each example program `match`es a CLI enum |
| Model code | One `llama_model_base` subclass per arch: `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` | One `nn.Module` per arch, implementing the minimal `VllmModel` protocol | `trait NormalModel`, used as `Box<dyn NormalModel>`, built by a `NormalModelLoader` | One concrete `ModelWeights` per file, with no shared trait |
| Hyperparameters | One flat `llama_hparams` with per-layer arrays (`n_head_kv(il)`, `is_swa(il)`, `is_recr(il)`) | HF config; each layer reads `layer_types[i]` | serde config; GGUF metadata is rebuilt into an HF-style config | Read ad hoc in each file |
| Shared blocks | `build_norm`, `build_attn`, `build_ffn`, `build_rope` on `llm_graph_context` | Shared layer classes (`Attention`, `RMSNorm`, `ShortConv`) | Shared layers module | Partly shared; RoPE and MLP are copied per file |
| Per-layer state | `llama_memory_i`, with `kv_cache`, `memory_recurrent`, `memory_hybrid`, `memory_hybrid_iswa` and more; `create_memory` picks one | Each layer reports a cache spec (`AttentionSpec`, `MambaSpec`); sliding window is an allocation policy, not a layout | `enum HybridLayerCache { Attention(KvCache), Recurrent(..) }`; `KvCache::Rotating` for sliding window | State stored in `Option<Tensor>` fields inside layers |
| Within one model | Hybrid layers branch on `is_recr(il)` | One decoder layer holds either attention or short conv | `enum LayerImpl { Attention, Conv }` | `enum LayerKind { Attention, ShortConv }` |
| Several models | `llama-server` router mode: one instance per model, routed by the request's `model`, LRU-unloaded | One base model per process; LoRA adapters switch per request | One engine thread per model in a `HashMap` | Not handled |

What the projects themselves show as pain points:

- **llama.cpp.**
  - Adding an architecture means editing switches in many files: the enum, the factory, `llm_arch_is_hybrid`, `create_memory`, the rope type, and the vocab and template string chains.
  - `llama_hparams` carries fields that only one architecture uses.
  - Each combination of attention variant and recurrent state became its own memory class.
- **mistral.rs.**
  - `NormalModel` and `Pipeline` grew mixin supertraits and default methods that return "unsupported".
  - The top-level `EitherCache` has accessors that panic.
  - LFM3's sliding-window layers are patched into the cache after it is built.
  - It deleted its separate GGUF model copies (PR #2365) so each architecture has one implementation.
- **candle.**
  - Keeping cache state inside the layers ties a model to one sequence.
  - The GGUF and safetensors versions of a model are separate files.

## Abstractions

The project rule is no trait without two real implementations. Qwen3 and LFM3
are two, and the traits below are planned for more architectures after them.
Anything without two users yet is a documented extension point, not code.

### `Model` trait

A model is used through `Arc<dyn Model>`, so the server and `generate` pick
the architecture at run time from the file:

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
    /// Logits of every position of `tokens`, continuing after the tokens
    /// already in `cache`. Nothing is added to the cache on error.
    fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>>;
}
```

- The trait covers exactly what callers use today.
  - `Engine` calls `forward` and needs the vocabulary size.
  - `nerva-server` and `generate` load a model, and the tests do the same.
- Later capabilities each get a small trait of their own, for example batched prefill or MoE routing traces. They are not added as default methods on `Model`, which is how mistral.rs's traits grew.

### Loading

```rust
pub fn load(src: &impl ModelSource) -> Result<Arc<dyn Model>>;
pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<dyn Model>>;
```

- `load` matches on `general.architecture` (`"qwen3"`, `"lfm3"`) and calls that architecture's constructor. Any other value is `Error::UnsupportedArchitecture`.
- This `match` is the registry, the same as llama.cpp's factory.
- Loading is a function, not a trait method, because constructors are not object-safe and `ModelSource` has generic methods.
- Each architecture reads GGUF tensor names directly. GGUF is our only format, so there is no name mapper and no second copy of the model.

### Modules

```text
models/mod.rs     Model trait, ModelInfo, load(), shared metadata readers
models/qwen3.rs   Qwen3Config and Qwen3 (today's config.rs and model.rs)
models/lfm3.rs    Lfm3Config and Lfm3
layers.rs         Blocks both architectures call: attention (QK norm, NEOX
                  RoPE with frequency factors, optional per-head output gate,
                  optional window), SwiGLU, short conv, norm helpers, scratch
cache.rs          Cache, LayerCacheSpec (replaces kv_cache.rs)
```

- Each architecture owns its config and its layer loop, as in llama.cpp's per-architecture hooks.
- The math lives in `layers`, the counterpart of `build_attn` and `build_ffn`.
- Inside one model, a layer's kind is an enum that the loop `match`es: LFM3 has `enum Mixer { Attention, ShortConv }`. There is no `dyn Layer`. mistral.rs and candle both landed here.

### Cache

The model declares what each layer needs, and one shared `Cache` allocates and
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

- **Shared rules.** `Cache` holds one state per layer and implements `len`, `capacity` and `clear` in one place. It also implements the guarantee that a failed `forward` adds nothing to the cache. Every model gets these for free, and they are tested once.
- **What each model declares.**
  - Qwen3 declares one `Full` per layer.
  - LFM3 declares 13 `Conv`, 6 `Full` and 5 `Sliding`.
- **Sliding.** A sliding layer first stores every position, like `Full`, and only bounds what attention reads. A ring buffer of `window` slots is a later memory optimisation behind the same spec.
- **Conv.** A conv layer stores `channels × (kernel - 1)` floats, whatever the context length.
- **Room for a model's own state.**
  - `new_cache` is a trait method with a default, so a model can still build its cache another way.
  - A future kind of state that the shared specs cannot describe, such as an SSM state or a compressed MLA cache, is handled by this rule:
    - If more than one model could use it, it becomes a new shared variant.
    - If it belongs to one model, it becomes a `LayerCacheSpec::Custom` layer. Its state sits behind a small `LayerState` trait (`clear`, `len`) that the model creates and reads itself.
  - `Custom` and `LayerState` are not written until a model needs them.

### Model info and generation defaults

`ModelInfo` is plain data, read from GGUF when the model loads.

- **EOS ids** come from `tokenizer.ggml.eos_token_id`.
  - `nerva-server` and `generate` stop on these, as well as on the named tokens they stop on today (`<|im_end|>`, `<|endoftext|>`).
  - This means a new model does not need its stop token added to a list.
- **Sampling defaults** from `general.sampling.*` are recorded. LFM3 ships `temp 0.1`, `top_k 50` and `penalty_repeat 1.1`. The sampler has no top-k or repetition penalty yet; adding them is a separate change.

### Chat template

- **The `generation` tag.** LFM3's template wraps the assistant turn in `{%- generation -%}…{%- endgeneration -%}`. This is a transformers extension that minijinja rejects, so `ChatTemplate` removes these tags before it compiles the template.
- **Thinking.** The template already honours `enable_thinking=false`, which we pass today.
- **Tool calls.** LFM3 writes tool calls as XML: `<tool_call><function=NAME><parameter=K>…`. Parsing them is the server's job and is not part of this work.

## LFM3-1.7B

The numbers below come from the model's `config.json`, the transformers
`lfm3` model and the GGUF header of `LiquidAI/LFM3-1.7B-GGUF`. llama.cpp's
`src/models/lfm3.cpp` implements the same model.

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

One layer, where the mixer is either attention or short conv:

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

### What the current code lacks

- **Metadata.** `weights.rs` converts only scalar values. LFM3 needs integer and bool arrays.
- **RoPE.** `ops::cpu::rope_neox` rotates every pair with one θ. LFM3 needs frequency factors and a θ per layer.
- **Kernels.** `sigmoid`, the 7-tap causal conv, and window bounds in attention are all missing.
- **Tensor loading.** Only 1-D tensors can be loaded as plain float vectors. The conv weight is 2-D F32.
- **Chat template.** The `generation` tag, described above.
- **Reference script.** `scripts/inference/reference_logits.py` builds only Qwen3 models. It also quantises every 2-D tensor, but the conv weight's rows of 7 cannot be split into 32-element blocks, so it must stay F32.
- **Published GGUFs.** Only `BF16`, `F16` and `Q8_0` load as they are. The other files use K-quants or NVFP4; even `QAD-Q4_0` stores its embedding as `Q6_K`. Like Qwen3, the tests use our own `BF16` conversion and `llama-quantize --pure` copies. K-quant kernels are a separate milestone.

## Serving several models

One `nerva-server` process serves one model; `--name` sets the name it answers
to. That is what llama.cpp and vLLM do inside one instance, and mistral.rs's
multi-model mode is one engine per model as well. Serving several models at
once is a router that starts, stops and forwards to such instances. It sits
above `inference`, as a router mode of `inference-server` or as a
`harness-core` provider, and is not part of this work.

## Plan

Each step is one PR and leaves `main` green.

1. **Trait and cache, no behaviour change.**
   - Add `Model`, `load`, `Cache` with `LayerCacheSpec`, and `layers`.
   - Qwen3 moves behind the trait.
   - `Engine`, `nerva-server`, `generate` and the tests switch to `Arc<dyn Model>`.
   - Every existing Qwen3 fixture and server test passes unchanged.
2. **LFM3 building blocks.** Array metadata, RoPE frequency factors, sigmoid, the short conv, sliding-window bounds, the output gate and sandwich norms. Each has a unit test against a scalar reference.
3. **LFM3 model and tiny fixture.**
   - Bump `transformers` to 5.24.1, the first release with native `lfm3`, and regenerate the Qwen3 fixtures in the same PR.
   - Add an LFM3 `tiny` mode to the reference script: a random model with conv, full and sliding layers, with the conv weight kept in F32.
   - Add `lfm3_tiny.rs`, checked in CI against transformers and llama.cpp.
   - The pinned llama.cpp commit already has `lfm3`.
4. **The real model.**
   - LFM3-1.7B in `BF16`, plus our own `Q8_0` and `Q4_0`, checked behind `#[ignore]`.
   - The chat-template fix and EOS ids from GGUF.
   - `nerva-server` serves it.

Later, separately: K-quant kernels, a ring buffer for sliding-window layers,
top-k and repetition penalty in the sampler, and a multi-model router.
