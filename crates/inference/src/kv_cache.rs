//! Key/value cache for one sequence.

use crate::config::Config;
use crate::error::{Error, Result};

/// Keys and values of every past token, so each new token only computes its own.
///
/// Each layer has one contiguous `f32` buffer for keys and one for values, laid
/// out as `[position][kv_head][head_dim]`. There is no paging: the capacity is
/// fixed when the cache is created.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    capacity: usize,
    len: usize,
    /// Floats per position: `n_kv_heads * head_dim`.
    stride: usize,
}

impl KvCache {
    /// Creates an empty cache that can hold `capacity` tokens.
    pub fn new(config: &Config, capacity: usize) -> Self {
        let stride = config.n_kv_heads * config.head_dim;
        let buf = || vec![0.0; capacity * stride];
        KvCache {
            keys: (0..config.n_layers).map(|_| buf()).collect(),
            values: (0..config.n_layers).map(|_| buf()).collect(),
            capacity,
            len: 0,
            stride,
        }
    }

    /// Number of tokens stored.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no tokens are stored.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of tokens.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forgets all tokens, keeping the allocation.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Fails if `n` more tokens would not fit.
    pub(crate) fn reserve(&self, n: usize) -> Result<()> {
        let requested = self.len + n;
        if requested > self.capacity {
            return Err(Error::ContextOverflow {
                capacity: self.capacity,
                requested,
            });
        }
        Ok(())
    }

    /// Stores key and value of the token at `pos` in `layer`.
    pub(crate) fn write(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let range = pos * self.stride..(pos + 1) * self.stride;
        self.keys[layer][range.clone()].copy_from_slice(k);
        self.values[layer][range].copy_from_slice(v);
    }

    /// Keys and values of positions `0..n` in `layer`.
    pub(crate) fn layer(&self, layer: usize, n: usize) -> (&[f32], &[f32]) {
        let end = n * self.stride;
        (&self.keys[layer][..end], &self.values[layer][..end])
    }

    /// Marks `n` more tokens as stored.
    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
    }
}
