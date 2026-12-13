//! The Qwen3 MoE forward pass, checked against the dense one.
//!
//! An MoE layer whose chosen experts hold the dense model's feed-forward
//! weights must produce the dense model's output: the router, the top-k
//! selection, the weight normalisation and the combination all have to be
//! right for that to hold, and the attention half is shared code. The real
//! model is checked against `transformers` and llama.cpp by
//! `tests/qwen3moe_tiny.rs`.
//!
//! The same models are used to check what a pass records in a
//! [`RouteTrace`].

use std::collections::HashMap;
use std::sync::Arc;

use inference::weights::{SharedBytes, Value};
use inference::{Error, Model, ModelSource, Qwen3, Qwen3Moe, RouteTrace, Tensor, TensorType};

const VOCAB: usize = 5;
const HIDDEN: usize = 4;
const HEAD_DIM: usize = 2;
const N_HEADS: usize = 2;
const N_KV_HEADS: usize = 1;
const FF: usize = 3;
const N_EXPERTS: usize = 4;
const TOKENS: [u32; 4] = [0, 3, 1, 4];

/// A model source held in plain memory.
#[derive(Default)]
struct Source {
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, Tensor>,
}

impl ModelSource for Source {
    fn metadata(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    fn tensor(&self, name: &str) -> inference::Result<Option<&Tensor>> {
        Ok(self.tensors.get(name))
    }
}

impl Source {
    fn meta(&mut self, key: &str, value: Value) -> &mut Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Adds an `F32` tensor of `shape`, filled from `values`.
    fn put(&mut self, name: &str, shape: &[usize], values: &[f32]) -> &mut Self {
        assert_eq!(values.len(), shape.iter().product::<usize>(), "{name}");
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let len = bytes.len();
        let buf: SharedBytes = Arc::new(bytes);
        let t = Tensor::new(TensorType::F32, shape.to_vec(), buf, 0..len).unwrap();
        self.tensors.insert(name.into(), t);
        self
    }
}

/// Deterministic weights, spread around zero. The default initialisation of
/// a near-zero matrix would hide a wrong expert being read.
fn weights(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 0.5
        })
        .collect()
}

/// Norm scales, around one.
fn norms(n: usize, seed: u32) -> Vec<f32> {
    weights(n, seed).iter().map(|v| 1.0 + 0.2 * v).collect()
}

/// The attention weights, embeddings and head both architectures share, and
/// the metadata keys they both need under `arch`.
fn shared(arch: &str) -> Source {
    let q_dim = N_HEADS * HEAD_DIM;
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    let mut s = Source::default();
    s.meta("general.architecture", Value::String(arch.into()))
        .meta(&format!("{arch}.block_count"), Value::U32(1))
        .meta(
            &format!("{arch}.embedding_length"),
            Value::U32(HIDDEN as u32),
        )
        .meta(
            &format!("{arch}.attention.head_count"),
            Value::U32(N_HEADS as u32),
        )
        .meta(
            &format!("{arch}.attention.head_count_kv"),
            Value::U32(N_KV_HEADS as u32),
        )
        .meta(
            &format!("{arch}.attention.key_length"),
            Value::U32(HEAD_DIM as u32),
        )
        .meta(
            &format!("{arch}.attention.value_length"),
            Value::U32(HEAD_DIM as u32),
        )
        .meta(&format!("{arch}.context_length"), Value::U32(32))
        .meta(&format!("{arch}.rope.freq_base"), Value::F32(1e6))
        .meta(
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-6),
        );
    s.put(
        "token_embd.weight",
        &[VOCAB, HIDDEN],
        &weights(VOCAB * HIDDEN, 1),
    )
    .put(
        "output.weight",
        &[VOCAB, HIDDEN],
        &weights(VOCAB * HIDDEN, 2),
    )
    .put("output_norm.weight", &[HIDDEN], &norms(HIDDEN, 3))
    .put("blk.0.attn_norm.weight", &[HIDDEN], &norms(HIDDEN, 4))
    .put(
        "blk.0.attn_q.weight",
        &[q_dim, HIDDEN],
        &weights(q_dim * HIDDEN, 5),
    )
    .put(
        "blk.0.attn_k.weight",
        &[kv_dim, HIDDEN],
        &weights(kv_dim * HIDDEN, 6),
    )
    .put(
        "blk.0.attn_v.weight",
        &[kv_dim, HIDDEN],
        &weights(kv_dim * HIDDEN, 7),
    )
    .put("blk.0.attn_q_norm.weight", &[HEAD_DIM], &norms(HEAD_DIM, 8))
    .put("blk.0.attn_k_norm.weight", &[HEAD_DIM], &norms(HEAD_DIM, 9))
    .put(
        "blk.0.attn_output.weight",
        &[HIDDEN, q_dim],
        &weights(HIDDEN * q_dim, 10),
    )
    .put("blk.0.ffn_norm.weight", &[HIDDEN], &norms(HIDDEN, 11));
    s
}

/// The dense feed-forward weights, the same ones the experts below hold.
fn ffn() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        weights(FF * HIDDEN, 12),
        weights(FF * HIDDEN, 13),
        weights(HIDDEN * FF, 14),
    )
}

fn dense_source() -> Source {
    let mut s = shared("qwen3");
    s.meta("qwen3.feed_forward_length", Value::U32(FF as u32));
    let (gate, up, down) = ffn();
    s.put("blk.0.ffn_gate.weight", &[FF, HIDDEN], &gate)
        .put("blk.0.ffn_up.weight", &[FF, HIDDEN], &up)
        .put("blk.0.ffn_down.weight", &[HIDDEN, FF], &down);
    s
}

fn dense() -> Qwen3 {
    Qwen3::from_source(&dense_source()).unwrap()
}

/// A MoE source whose first `used` experts hold the dense feed-forward
/// weights, and whose router scores every expert alike.
///
/// A router of zeros gives every expert the same probability, so the top-k
/// selection falls back to expert order and picks the first `used` of them,
/// each with weight `1 / used` after normalisation.
fn moe_source(used: usize) -> Source {
    let mut s = shared("qwen3moe");
    s.meta("qwen3moe.expert_count", Value::U32(N_EXPERTS as u32))
        .meta("qwen3moe.expert_used_count", Value::U32(used as u32))
        .meta("qwen3moe.expert_feed_forward_length", Value::U32(FF as u32));
    let (gate, up, down) = ffn();
    // Experts past the chosen ones hold different weights, so reading the
    // wrong one cannot pass.
    let stack = |one: &[f32], seed: u32| {
        let mut all = Vec::with_capacity(N_EXPERTS * one.len());
        for e in 0..N_EXPERTS {
            if e < used {
                all.extend_from_slice(one);
            } else {
                all.extend(weights(one.len(), seed + e as u32));
            }
        }
        all
    };
    s.put(
        "blk.0.ffn_gate_inp.weight",
        &[N_EXPERTS, HIDDEN],
        &[0.0; N_EXPERTS * HIDDEN],
    )
    .put(
        "blk.0.ffn_gate_exps.weight",
        &[N_EXPERTS, FF, HIDDEN],
        &stack(&gate, 20),
    )
    .put(
        "blk.0.ffn_up_exps.weight",
        &[N_EXPERTS, FF, HIDDEN],
        &stack(&up, 40),
    )
    .put(
        "blk.0.ffn_down_exps.weight",
        &[N_EXPERTS, HIDDEN, FF],
        &stack(&down, 60),
    );
    s
}

fn logits(model: &impl Model) -> Vec<f32> {
    let mut cache = model.new_cache(16);
    model.forward(&TOKENS, &mut cache).unwrap()
}

/// With one expert used, the MoE layer is the dense layer.
#[test]
fn one_expert_matches_the_dense_model() {
    let moe = Qwen3Moe::from_source(&moe_source(1)).unwrap();
    assert_eq!(logits(&moe), logits(&dense()));
}

/// With two experts holding the same weights, the normalised gates are 0.5
/// each and their outputs add back up to the dense layer's.
#[test]
fn two_equal_experts_match_the_dense_model() {
    let moe = Qwen3Moe::from_source(&moe_source(2)).unwrap();
    assert_eq!(logits(&moe), logits(&dense()));
}

/// Which experts a layer holds is not what it runs: three experts hold the
/// dense weights but only two are used, and the answer does not change.
#[test]
fn unused_experts_do_not_change_the_answer() {
    let mut source = moe_source(2);
    let (gate, _, _) = ffn();
    let mut stacked = Vec::new();
    for e in 0..N_EXPERTS {
        if e < 3 {
            stacked.extend_from_slice(&gate);
        } else {
            stacked.extend(weights(gate.len(), 99));
        }
    }
    source.put(
        "blk.0.ffn_gate_exps.weight",
        &[N_EXPERTS, FF, HIDDEN],
        &stacked,
    );
    let moe = Qwen3Moe::from_source(&source).unwrap();
    assert_eq!(logits(&moe), logits(&dense()));
}

#[test]
fn config_and_architecture_come_from_metadata() {
    let model = inference::load(&moe_source(2)).unwrap();
    assert_eq!(model.info().architecture, "qwen3moe");
    assert_eq!(model.info().vocab_size, VOCAB);

    let moe = Qwen3Moe::from_source(&moe_source(2)).unwrap();
    let c = moe.config();
    assert_eq!(c.n_experts, N_EXPERTS);
    assert_eq!(c.n_experts_used, 2);
    assert_eq!(c.expert_ff_size, FF);
    assert_eq!(c.n_layers, 1);
}

#[test]
fn rejects_using_more_experts_than_a_layer_has() {
    let source = moe_source(N_EXPERTS + 1);
    assert!(matches!(
        Qwen3Moe::from_source(&source),
        Err(Error::InvalidConfig(_))
    ));
}

#[test]
fn rejects_a_missing_expert_tensor() {
    let mut source = moe_source(2);
    source.tensors.remove("blk.0.ffn_up_exps.weight");
    assert!(matches!(
        Qwen3Moe::from_source(&source),
        Err(Error::MissingTensor(name)) if name == "blk.0.ffn_up_exps.weight"
    ));
}

/// Every layer records every token's routing, and nothing else.
#[test]
fn a_pass_records_what_it_routed() {
    const USED: usize = 2;
    let trace = Arc::new(RouteTrace::new(1, N_EXPERTS).with_detail());
    let moe = Qwen3Moe::from_source(&moe_source(USED))
        .unwrap()
        .with_route_trace(trace.clone());
    logits(&moe);

    // One record per layer per token, each naming `USED` experts. The
    // models here have one layer.
    assert_eq!(trace.total() as usize, TOKENS.len() * USED);
    let mut detail = Vec::new();
    trace.write_detail(&mut detail).unwrap();
    let lines: Vec<&str> = std::str::from_utf8(&detail).unwrap().lines().collect();
    assert_eq!(lines.len(), TOKENS.len());
    assert!(
        lines[0].starts_with(r#"{"pos":0,"layer":0,"experts":[0,1]"#),
        "{}",
        lines[0]
    );

    // A router of zeros picks the first `USED` experts, and only those.
    assert_eq!(trace.count(0, 0), TOKENS.len() as u32);
    assert_eq!(trace.count(0, 1), TOKENS.len() as u32);
    for e in USED..N_EXPERTS {
        assert_eq!(trace.count(0, e), 0, "expert {e} was never chosen");
    }
}

/// A model records only into the trace it was given: a pass by a model
/// without one leaves another trace untouched.
#[test]
fn a_model_without_a_trace_records_nothing() {
    let trace = Arc::new(RouteTrace::new(1, N_EXPERTS));
    let traced = Qwen3Moe::from_source(&moe_source(2))
        .unwrap()
        .with_route_trace(trace.clone());
    let untraced = Qwen3Moe::from_source(&moe_source(2)).unwrap();

    logits(&untraced);
    assert_eq!(trace.total(), 0);
    logits(&traced);
    assert!(trace.total() > 0);
}

/// `load_traced` picks the architecture the way `load` does, and attaches a
/// trace sized from that architecture's own configuration.
#[test]
fn load_traced_attaches_a_trace_to_the_model_it_picked() {
    const USED: usize = 2;
    let (model, trace) = inference::load_traced(&moe_source(USED), true).unwrap();
    assert_eq!(model.info().architecture, "qwen3moe");

    let mut cache = model.new_cache(16);
    model.forward(&TOKENS, &mut cache).unwrap();

    assert_eq!(trace.total() as usize, TOKENS.len() * USED);
    let mut detail = Vec::new();
    trace.write_detail(&mut detail).unwrap();
    let detail = std::str::from_utf8(&detail).unwrap();
    assert_eq!(detail.lines().count(), TOKENS.len());
}

/// Without detail the counts are still kept, which is what `--route-counts`
/// alone asks for: they do not grow with the run.
#[test]
fn load_traced_without_detail_counts_but_keeps_no_records() {
    let (model, trace) = inference::load_traced(&moe_source(2), false).unwrap();
    let mut cache = model.new_cache(16);
    model.forward(&TOKENS, &mut cache).unwrap();

    assert!(trace.total() > 0);
    let mut detail = Vec::new();
    trace.write_detail(&mut detail).unwrap();
    assert!(detail.is_empty(), "no detail was asked for");
}

/// An architecture that does not route is refused by name, rather than
/// loaded and left recording nothing.
#[test]
fn load_traced_refuses_an_architecture_that_does_not_route() {
    assert!(matches!(
        inference::load_traced(&dense_source(), false),
        Err(Error::UnsupportedArchitecture(arch)) if arch == "qwen3"
    ));
}
