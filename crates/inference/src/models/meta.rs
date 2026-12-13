//! Reading hyperparameters out of a model's metadata.
//!
//! GGUF prefixes a model's own keys with its architecture name, and the same
//! few checks guard every architecture: sizes that must be non-zero, head
//! counts that must group, a head size that must be even. [`Meta`] holds the
//! source and the prefix so each architecture's `from_source` states only
//! what is its own.

use crate::error::{Error, Result};
use crate::weights::ModelSource;

/// A model's metadata, read under its architecture's key prefix.
///
/// The source is held by type rather than as `&dyn ModelSource` because
/// [`ModelSource::require`] is generic over what it reads, so a trait object
/// cannot call it. The bound lives on the impl: only [`Meta::new`] builds
/// one, and on the type it would have to be repeated wherever `Meta` is
/// named.
pub(crate) struct Meta<'a, S> {
    src: &'a S,
    arch: &'a str,
}

impl<'a, S: ModelSource> Meta<'a, S> {
    /// Checks that the source's `general.architecture` is `arch`, then reads
    /// that architecture's keys.
    pub(crate) fn new(src: &'a S, arch: &'a str) -> Result<Self> {
        let found: &str = src.require("general.architecture")?;
        if found != arch {
            return Err(Error::UnsupportedArchitecture(found.into()));
        }
        Ok(Meta { src, arch })
    }

    /// `{arch}.{key}`: the full name of one of the model's own keys.
    pub(crate) fn key(&self, key: &str) -> String {
        format!("{}.{key}", self.arch)
    }

    /// A size: it must be present, non-zero and fit in `usize`, none of which
    /// the metadata format requires.
    pub(crate) fn int(&self, key: &str) -> Result<usize> {
        let full = self.key(key);
        let v: u64 = self.src.require(&full)?;
        size(full, v)
    }

    /// A float, such as an epsilon or a RoPE base frequency.
    pub(crate) fn float(&self, key: &str) -> Result<f32> {
        self.src.require(&self.key(key))
    }

    /// An array of integers, such as one entry per layer.
    pub(crate) fn ints(&self, key: &str) -> Result<Vec<u64>> {
        self.src.require(&self.key(key))
    }

    /// An array of booleans, such as one entry per layer.
    pub(crate) fn bools(&self, key: &str) -> Result<Vec<bool>> {
        self.src.require(&self.key(key))
    }

    /// Size of one attention head, `attention.key_length`.
    ///
    /// RoPE rotates its elements in pairs and the cache stores keys and
    /// values alike, so the size must be even and the same for both.
    pub(crate) fn head_dim(&self) -> Result<usize> {
        let head_dim = self.int("attention.key_length")?;
        if head_dim % 2 != 0 || self.int("attention.value_length")? != head_dim {
            return Err(Error::InvalidConfig(
                "head size must be even and equal for keys and values".into(),
            ));
        }
        Ok(head_dim)
    }

    /// Rows of `token_embd.weight`: the vocabulary the weights cover, which
    /// may be larger than the tokenizer's.
    pub(crate) fn vocab_size(&self) -> Result<usize> {
        let embd = self
            .src
            .tensor("token_embd.weight")?
            .ok_or_else(|| Error::MissingTensor("token_embd.weight".into()))?;
        match *embd.shape() {
            [vocab, _] => Ok(vocab),
            _ => Err(Error::InvalidConfig(
                "token_embd.weight must be two-dimensional".into(),
            )),
        }
    }
}

/// `v` as a non-zero `usize`, reported against the full `key` it came from.
///
/// The metadata format requires neither, and a size of zero would divide by
/// zero later. Separate from [`Meta::int`] for sizes that arrive inside an
/// array rather than on a key of their own.
pub(crate) fn size(key: String, v: u64) -> Result<usize> {
    usize::try_from(v)
        .ok()
        .filter(|v| *v > 0)
        .ok_or(Error::MissingMetadata(key))
}

/// Checks that `n_heads` query heads divide evenly into `n_kv_heads` groups,
/// as grouped-query attention needs. `n_kv_heads` comes from [`Meta::int`] or
/// [`size`], so it is non-zero.
pub(crate) fn check_grouping(n_heads: usize, n_kv_heads: usize) -> Result<()> {
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(Error::InvalidConfig(format!(
            "{n_heads} query heads cannot be grouped over {n_kv_heads} KV heads"
        )));
    }
    Ok(())
}
