//! Per-sequence cache of what each layer keeps from past tokens.

use crate::error::{Error, Result};

/// What one layer keeps per sequence. A model declares one per layer through
/// [`Model::cache_specs`](crate::Model::cache_specs), and [`Cache`] allocates
/// and manages the state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerCacheSpec {
    /// Keys and values of every position.
    Full {
        /// Number of key/value heads.
        kv_heads: usize,
        /// Size of one head.
        head_dim: usize,
    },
}

/// Keys and values of one full-attention layer, laid out as
/// `[position][kv_head][head_dim]`.
#[derive(Debug, Clone)]
struct KvLayer {
    keys: Vec<f32>,
    values: Vec<f32>,
    /// Floats per position: `kv_heads * head_dim`.
    stride: usize,
}

/// The state every layer keeps from past tokens, so each new token only
/// computes its own.
///
/// One cache holds one sequence. There is no paging: the capacity is fixed
/// when the cache is created. The token count is shared by all layers, so
/// the rule that a failed forward pass adds nothing is kept here, once.
#[derive(Debug, Clone)]
pub struct Cache {
    layers: Vec<KvLayer>,
    capacity: usize,
    len: usize,
}

impl Cache {
    /// Creates an empty cache with one layer per spec, holding `capacity`
    /// tokens.
    pub fn new(specs: &[LayerCacheSpec], capacity: usize) -> Self {
        let layers = specs
            .iter()
            .map(|spec| match *spec {
                LayerCacheSpec::Full { kv_heads, head_dim } => {
                    let stride = kv_heads * head_dim;
                    KvLayer {
                        keys: vec![0.0; capacity * stride],
                        values: vec![0.0; capacity * stride],
                        stride,
                    }
                }
            })
            .collect();
        Cache {
            layers,
            capacity,
            len: 0,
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
        let l = &mut self.layers[layer];
        let range = pos * l.stride..(pos + 1) * l.stride;
        l.keys[range.clone()].copy_from_slice(k);
        l.values[range].copy_from_slice(v);
    }

    /// Keys and values of positions `0..n` in `layer`.
    pub(crate) fn layer(&self, layer: usize, n: usize) -> (&[f32], &[f32]) {
        let l = &self.layers[layer];
        let end = n * l.stride;
        (&l.keys[..end], &l.values[..end])
    }

    /// Marks `n` more tokens as stored.
    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(capacity: usize) -> Cache {
        let spec = LayerCacheSpec::Full {
            kv_heads: 2,
            head_dim: 3,
        };
        Cache::new(&[spec, spec], capacity)
    }

    #[test]
    fn reserve_rejects_overflow() {
        let mut c = cache(4);
        assert!(c.reserve(4).is_ok());
        c.advance(3);
        assert!(matches!(
            c.reserve(2),
            Err(Error::ContextOverflow {
                capacity: 4,
                requested: 5
            })
        ));
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn layers_are_separate_and_clear_keeps_capacity() {
        let mut c = cache(4);
        c.write(0, 0, &[1.0; 6], &[2.0; 6]);
        c.write(1, 0, &[3.0; 6], &[4.0; 6]);
        c.advance(1);
        assert_eq!(c.layer(0, 1), (&[1.0; 6][..], &[2.0; 6][..]));
        assert_eq!(c.layer(1, 1), (&[3.0; 6][..], &[4.0; 6][..]));

        c.clear();
        assert!(c.is_empty());
        assert_eq!(c.capacity(), 4);
    }
}
