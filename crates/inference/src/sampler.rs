//! Choosing the next token from a row of logits.

use crate::error::{Error, Result};
use crate::ops::cpu;

/// Picks the next token: greedy, or a random draw with temperature and top-p
/// (nucleus) filtering.
///
/// Random draws use a small built-in generator with an explicit seed, so a
/// run is reproducible for the same seed and logits.
#[derive(Debug, Clone)]
pub struct Sampler {
    temperature: f32,
    top_p: f32,
    rng: SplitMix64,
    /// Reused between calls to avoid allocating a vocabulary-sized buffer
    /// per token.
    probs: Vec<f32>,
    order: Vec<u32>,
}

impl Sampler {
    /// Always picks the most likely token.
    pub fn greedy() -> Self {
        Sampler {
            temperature: 0.0,
            top_p: 1.0,
            rng: SplitMix64(0),
            probs: Vec::new(),
            order: Vec::new(),
        }
    }

    /// Draws from the logits divided by `temperature`, keeping only the most
    /// likely tokens whose probabilities add up to `top_p`.
    ///
    /// A temperature of `0` is greedy. Fails unless `temperature` is finite
    /// and non-negative and `0 < top_p <= 1`.
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Result<Self> {
        if !(temperature.is_finite() && temperature >= 0.0) {
            return Err(Error::InvalidSamplerParams(format!(
                "temperature must be finite and >= 0, got {temperature}"
            )));
        }
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err(Error::InvalidSamplerParams(format!(
                "top_p must be in (0, 1], got {top_p}"
            )));
        }
        Ok(Sampler {
            temperature,
            top_p,
            rng: SplitMix64(seed),
            ..Self::greedy()
        })
    }

    /// The id of the chosen token. `logits` must not be empty.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        debug_assert!(!logits.is_empty());
        if self.temperature == 0.0 {
            return argmax(logits);
        }

        self.probs.clear();
        self.probs
            .extend(logits.iter().map(|&l| l / self.temperature));
        cpu::softmax(&mut self.probs);
        let probs = &self.probs;

        self.order.clear();
        self.order.extend(0..probs.len() as u32);
        let mut n = self.order.len();
        let mut total = 1.0;
        if self.top_p < 1.0 {
            self.order
                .sort_unstable_by(|&a, &b| probs[b as usize].total_cmp(&probs[a as usize]));
            // Smallest prefix of the most likely tokens whose mass reaches top_p.
            let mut sum = 0.0;
            n = 0;
            for &i in &self.order {
                sum += probs[i as usize];
                n += 1;
                if sum >= self.top_p {
                    break;
                }
            }
            total = sum;
        }
        let kept = &self.order[..n];

        // Inverse-CDF draw over the kept tokens, renormalised by their mass.
        let target = self.rng.next_f32() * total;
        let mut acc = 0.0;
        for &i in kept {
            acc += probs[i as usize];
            if target < acc {
                return i;
            }
        }
        // Rounding can leave `acc` a hair below `target`; the last kept token
        // is then the right answer.
        *kept.last().unwrap_or(&argmax(logits))
    }
}

/// Index of the largest logit; the first one on a tie.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// SplitMix64: tiny, fast, and good enough for sampling. Avoids a `rand`
/// dependency.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`, from the top 24 bits (an f32 mantissa's worth).
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax_and_first_on_tie() {
        let mut s = Sampler::greedy();
        assert_eq!(s.sample(&[0.1, 2.0, -1.0]), 1);
        assert_eq!(s.sample(&[3.0, 1.0, 3.0]), 0);
    }

    #[test]
    fn zero_temperature_is_greedy() {
        let mut s = Sampler::new(0.0, 0.9, 7).unwrap();
        for _ in 0..10 {
            assert_eq!(s.sample(&[0.0, 0.5, 0.4]), 1);
        }
    }

    #[test]
    fn tiny_top_p_keeps_only_the_most_likely_token() {
        let mut s = Sampler::new(1.0, 1e-6, 3).unwrap();
        for _ in 0..100 {
            assert_eq!(s.sample(&[0.0, 0.2, 0.1]), 1);
        }
    }

    #[test]
    fn same_seed_same_tokens() {
        let logits = [0.0, 0.5, 1.0, 0.2, 0.7];
        let draw = |seed| {
            let mut s = Sampler::new(1.0, 1.0, seed).unwrap();
            (0..50).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        assert_ne!(draw(42), draw(43));
    }

    #[test]
    fn draws_follow_the_distribution() {
        let logits = [0.75f32.ln(), 0.25f32.ln()];
        let mut s = Sampler::new(1.0, 1.0, 1).unwrap();
        let n = 10_000;
        let zeros = (0..n).filter(|_| s.sample(&logits) == 0).count();
        let freq = zeros as f32 / n as f32;
        assert!((freq - 0.75).abs() < 0.02, "frequency {freq}");
    }

    #[test]
    fn top_p_drops_the_tail() {
        // Probabilities 0.5, 0.3, 0.2: top_p = 0.7 keeps tokens 0 and 1.
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
        let mut s = Sampler::new(1.0, 0.7, 5).unwrap();
        let draws: Vec<u32> = (0..2_000).map(|_| s.sample(&logits)).collect();
        assert!(!draws.contains(&2));
        assert!(draws.contains(&0) && draws.contains(&1));
    }

    #[test]
    fn rejects_invalid_params() {
        for (t, p) in [
            (-0.1, 1.0),
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
            (1.0, 0.0),
            (1.0, 1.5),
            (1.0, f32::NAN),
        ] {
            assert!(
                matches!(Sampler::new(t, p, 0), Err(Error::InvalidSamplerParams(_))),
                "temperature {t}, top_p {p}"
            );
        }
    }
}
