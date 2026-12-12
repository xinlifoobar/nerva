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
    /// Keys and values; attention reads only the last `window` positions.
    ///
    /// Every position is still stored, as for [`Full`](Self::Full): a ring
    /// buffer of `window` slots would save memory, but nothing needs it yet.
    Sliding {
        /// Number of key/value heads.
        kv_heads: usize,
        /// Size of one head.
        head_dim: usize,
        /// Number of positions, the current one included, attention reads.
        window: usize,
    },
    /// The last `kernel - 1` inputs of a causal depthwise convolution.
    Conv {
        /// Number of channels the convolution runs over.
        channels: usize,
        /// Number of taps, the current input included.
        kernel: usize,
    },
}

/// The state of one layer.
#[derive(Debug, Clone)]
enum LayerState {
    /// Keys and values, laid out as `[position][kv_head][head_dim]`.
    Kv {
        keys: Vec<f32>,
        values: Vec<f32>,
        /// Floats per position: `kv_heads * head_dim`.
        stride: usize,
    },
    /// Past convolution inputs, laid out as `[channel][kernel - 1]`, oldest
    /// first. Its size does not depend on the number of tokens.
    Conv(Vec<f32>),
}

/// The state every layer keeps from past tokens, so each new token only
/// computes its own.
///
/// One cache holds one sequence. There is no paging: the capacity is fixed
/// when the cache is created. The token count is shared by all layers, so
/// the rule that a failed forward pass adds nothing is kept here, once.
#[derive(Debug, Clone)]
pub struct Cache {
    layers: Vec<LayerState>,
    capacity: usize,
    len: usize,
}

impl Cache {
    /// Creates an empty cache with one layer per spec, holding `capacity`
    /// tokens.
    pub fn new(specs: &[LayerCacheSpec], capacity: usize) -> Self {
        let kv = |kv_heads: usize, head_dim: usize| {
            let stride = kv_heads * head_dim;
            LayerState::Kv {
                keys: vec![0.0; capacity * stride],
                values: vec![0.0; capacity * stride],
                stride,
            }
        };
        let layers = specs
            .iter()
            .map(|spec| match *spec {
                LayerCacheSpec::Full { kv_heads, head_dim }
                | LayerCacheSpec::Sliding {
                    kv_heads, head_dim, ..
                } => kv(kv_heads, head_dim),
                LayerCacheSpec::Conv { channels, kernel } => {
                    LayerState::Conv(vec![0.0; channels * kernel.saturating_sub(1)])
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
        // Key/value positions past `len` are never read, but convolution
        // state is read whole, so it must start from zero again.
        for layer in &mut self.layers {
            if let LayerState::Conv(state) = layer {
                state.fill(0.0);
            }
        }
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
    ///
    /// # Panics
    ///
    /// If `layer` is a convolution layer. A model builds its cache from its
    /// own specs, so it never asks a layer for the wrong kind of state.
    pub(crate) fn write(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        match &mut self.layers[layer] {
            LayerState::Kv {
                keys,
                values,
                stride,
            } => {
                let range = pos * *stride..(pos + 1) * *stride;
                keys[range.clone()].copy_from_slice(k);
                values[range].copy_from_slice(v);
            }
            LayerState::Conv(_) => panic!("layer {layer} has no keys and values"),
        }
    }

    /// Keys and values of positions `0..n` in `layer`.
    pub(crate) fn layer(&self, layer: usize, n: usize) -> (&[f32], &[f32]) {
        self.layer_range(layer, 0, n)
    }

    /// Keys and values of positions `start..end` in `layer`.
    ///
    /// # Panics
    ///
    /// If `layer` is a convolution layer; see [`Cache::write`].
    pub(crate) fn layer_range(&self, layer: usize, start: usize, end: usize) -> (&[f32], &[f32]) {
        match &self.layers[layer] {
            LayerState::Kv {
                keys,
                values,
                stride,
            } => {
                let range = start * stride..end * stride;
                (&keys[range.clone()], &values[range])
            }
            LayerState::Conv(_) => panic!("layer {layer} has no keys and values"),
        }
    }

    /// The convolution state of `layer`, `[channel][kernel - 1]`, oldest
    /// input first.
    ///
    /// # Panics
    ///
    /// If `layer` is a key/value layer; see [`Cache::write`].
    pub(crate) fn conv_state_mut(&mut self, layer: usize) -> &mut [f32] {
        match &mut self.layers[layer] {
            LayerState::Conv(state) => state,
            LayerState::Kv { .. } => panic!("layer {layer} has no convolution state"),
        }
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

    #[test]
    fn mixed_layers_keep_their_own_state() {
        let specs = [
            LayerCacheSpec::Conv {
                channels: 2,
                kernel: 3,
            },
            LayerCacheSpec::Sliding {
                kv_heads: 1,
                head_dim: 2,
                window: 2,
            },
        ];
        let mut c = Cache::new(&specs, 4);
        assert_eq!(c.conv_state_mut(0), &[0.0; 4]);
        c.conv_state_mut(0).copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        for pos in 0..3 {
            let p = pos as f32;
            c.write(1, pos, &[p, p], &[-p, -p]);
        }
        c.advance(3);
        // Sliding layers store every position; reads pick the window.
        assert_eq!(
            c.layer_range(1, 1, 3),
            (&[1.0, 1.0, 2.0, 2.0][..], &[-1.0, -1.0, -2.0, -2.0][..])
        );

        c.clear();
        assert_eq!(c.conv_state_mut(0), &[0.0; 4]);
    }
}
