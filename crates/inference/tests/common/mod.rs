//! Helpers shared by the integration tests.

use std::path::Path;

/// Tokens and logits written by `scripts/inference/reference_logits.py`.
pub struct Reference {
    pub tokens: Vec<u32>,
    pub vocab: usize,
    /// Row-major `[tokens.len()][vocab]`.
    pub logits: Vec<f32>,
}

impl Reference {
    pub fn load(path: impl AsRef<Path>) -> Reference {
        let bytes = std::fs::read(path).expect("read reference file");
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b));
        let n = words.next().unwrap() as usize;
        let vocab = words.next().unwrap() as usize;
        let tokens: Vec<u32> = words.by_ref().take(n).collect();
        let logits: Vec<f32> = words.map(f32::from_bits).collect();
        assert_eq!(logits.len(), n * vocab, "reference file is truncated");
        Reference {
            tokens,
            vocab,
            logits,
        }
    }
}

/// Largest absolute difference between two equal-length slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Index of the largest element.
pub fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

/// Asserts that every row's argmax matches and values are within `tol`.
pub fn assert_logits_match(actual: &[f32], expected: &[f32], vocab: usize, tol: f32) {
    for (i, (a, e)) in actual
        .chunks_exact(vocab)
        .zip(expected.chunks_exact(vocab))
        .enumerate()
    {
        let diff = max_abs_diff(a, e);
        eprintln!("position {i}: max abs diff {diff:e}");
        assert_eq!(argmax(a), argmax(e), "argmax differs at position {i}");
        assert!(diff <= tol, "position {i}: max abs diff {diff} > {tol}");
    }
}
