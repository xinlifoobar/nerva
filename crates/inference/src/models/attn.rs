//! The attention block the Qwen3 models share.
//!
//! Qwen3-MoE is Qwen3 with its feed-forward replaced, so both run the same
//! attention: QK-norm, NEOX RoPE over every past position, then the output
//! projection. The block is here rather than in [`crate::layers`] because it
//! drives a whole [`Scratch`], residual stream included, while `layers` keeps
//! to one buffer at a time.

use crate::cache::Cache;
use crate::error::Result;
use crate::layers::{self, add, matvec, matvecs};
use crate::load::{self, Matrix};
use crate::models::Scratch;
use crate::ops::cpu;
use crate::weights::ModelSource;

/// What an attention block needs from its model's configuration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnConfig {
    /// Width of the residual stream.
    pub(crate) hidden_size: usize,
    /// Number of query heads.
    pub(crate) n_heads: usize,
    /// Number of key/value heads (grouped-query attention).
    pub(crate) n_kv_heads: usize,
    /// Size of one attention head.
    pub(crate) head_dim: usize,
    /// RoPE base frequency.
    pub(crate) rope_theta: f32,
    /// Epsilon used by every RMSNorm.
    pub(crate) rms_norm_eps: f32,
}

/// One layer's attention weights, and the geometry they run with.
///
/// The geometry is copied in at load time so that a per-token call needs only
/// the position and the cache.
#[derive(Debug)]
pub(crate) struct Attn {
    config: AttnConfig,
    norm: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o: Matrix,
}

impl Attn {
    /// Loads layer `block`'s attention weights.
    pub(crate) fn load(src: &impl ModelSource, block: usize, config: AttnConfig) -> Result<Self> {
        let n = |s: &str| load::blk(block, s);
        let h = config.hidden_size;
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        Ok(Attn {
            config,
            norm: load::vector(src, &n("attn_norm"), h)?,
            q: load::matrix(src, &n("attn_q"), q_dim, h)?,
            k: load::matrix(src, &n("attn_k"), kv_dim, h)?,
            v: load::matrix(src, &n("attn_v"), kv_dim, h)?,
            q_norm: load::vector(src, &n("attn_q_norm"), config.head_dim)?,
            k_norm: load::vector(src, &n("attn_k_norm"), config.head_dim)?,
            o: load::matrix(src, &n("attn_output"), h, q_dim)?,
        })
    }

    /// Runs layer `l`'s attention at position `pos` and adds the result back
    /// into the residual stream.
    ///
    /// Leaves `s.xn` and `s.out` used, which the caller's feed-forward block
    /// overwrites next.
    pub(crate) fn forward(&self, l: usize, pos: usize, cache: &mut Cache, s: &mut Scratch) {
        let c = &self.config;
        let eps = c.rms_norm_eps;
        cpu::rms_norm(&s.x, &self.norm, eps, &mut s.xn);
        matvecs(
            &s.xn,
            [
                (&self.q, &mut s.attn.q),
                (&self.k, &mut s.attn.k),
                (&self.v, &mut s.attn.v),
            ],
        );
        let hd = c.head_dim;
        // No frequency factors: Qwen3 rotates every pair at the base
        // frequency.
        layers::qk_norm_rope(
            &mut s.attn.q,
            hd,
            &self.q_norm,
            eps,
            pos,
            c.rope_theta,
            None,
        );
        layers::qk_norm_rope(
            &mut s.attn.k,
            hd,
            &self.k_norm,
            eps,
            pos,
            c.rope_theta,
            None,
        );
        // A window start of 0: every layer attends over every past position.
        layers::attend(cache, l, pos, 0, c.n_kv_heads, hd, &mut s.attn);
        matvec(&self.o, &s.attn.heads, &mut s.out);
        add(&mut s.x, &s.out);
    }
}
