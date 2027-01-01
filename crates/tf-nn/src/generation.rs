//! Seeded sampling and request-local incremental decoding.
use crate::{decoder::KvCache, sequence::invalid, BpeTokenizer as Bpe, DecoderOnlyTransformer};
use tf_core::{
    Result, Rng,
    SliceArg::{Full, Index},
    Tensor,
};

#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    /// Zero selects greedy decoding.
    pub temperature: f32,
    /// Zero disables top-k filtering.
    pub top_k: usize,
    /// Keep the smallest prefix with at least this much probability mass.
    pub top_p: f32,
    pub seed: u64,
    pub max_new_tokens: usize,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_k: 0,
            top_p: 1.,
            seed: 42,
            max_new_tokens: 32,
        }
    }
}
impl Sampling {
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite()
            || self.temperature < 0.
            || !(0. < self.top_p && self.top_p <= 1.)
        {
            return Err(invalid(
                "expected finite temperature >= 0 and top_p in (0,1]",
            ));
        }
        Ok(())
    }
    fn distribution(
        &self,
        logits: &[f32],
        allowed: impl Fn(usize) -> bool,
    ) -> Result<Vec<(usize, f64)>> {
        self.validate()?;
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(invalid("non-finite logits"));
        }
        let mut choices: Vec<_> = logits
            .iter()
            .enumerate()
            .filter(|(id, _)| allowed(*id))
            .map(|(id, &x)| (id, x as f64))
            .collect();
        if choices.is_empty() {
            return Err(invalid("no allowed token"));
        }
        choices.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.temperature == 0. {
            return Ok(vec![(choices[0].0, 1.)]);
        }
        if self.top_k > 0 {
            choices.truncate(self.top_k);
        }
        let max = choices[0].1;
        for (_, x) in &mut choices {
            *x = ((*x - max) / self.temperature as f64).exp();
        }
        let mut mass = choices.iter().map(|p| p.1).sum::<f64>();
        if self.top_p < 1. {
            let target = mass * self.top_p as f64;
            let mut prefix = 0.;
            for i in 0..choices.len() {
                prefix += choices[i].1;
                if prefix >= target {
                    choices.truncate(i + 1);
                    mass = prefix;
                    break;
                }
            }
        }
        for (_, x) in &mut choices {
            *x /= mass;
        }
        Ok(choices)
    }
    fn draw(
        &self,
        logits: &[f32],
        rng: &mut Rng,
        allowed: impl Fn(usize) -> bool,
    ) -> Result<usize> {
        let choices = self.distribution(logits, allowed)?;
        let mut r = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for &(id, p) in &choices {
            if r < p {
                return Ok(id);
            }
            r -= p;
        }
        Ok(choices.last().unwrap().0)
    }
    pub fn sample(&self, logits: &[f32], rng: &mut Rng) -> Result<usize> {
        self.draw(logits, rng, |_| true)
    }
}

// Keep only the unfinished codepoint. A complete fallback byte vocabulary
// guarantees a path to valid UTF-8 within the remaining token budget.
pub(crate) fn continuation(pending: &[u8], bytes: &[u8], remaining: usize) -> Option<Vec<u8>> {
    let buf = [pending, bytes].concat();
    let end = match std::str::from_utf8(&buf) {
        Ok(_) => buf.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(_) => return None,
    };
    if std::str::from_utf8(&buf[..end])
        .ok()?
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
    {
        return None;
    }
    let suffix = &buf[end..];
    if let Some(&first) = suffix.first() {
        let size = first.leading_ones() as usize;
        if size - suffix.len() > remaining {
            return None;
        }
    }
    Some(suffix.to_vec())
}

impl DecoderOnlyTransformer {
    /// Return only newly generated text. EOS and the context limit stop decoding.
    pub fn generate(&self, bpe: &Bpe, prompt: &str, options: Sampling) -> Result<String> {
        options.validate()?;
        let config = self.config();
        if bpe.vocab_size() != config.vocab_size {
            return Err(invalid("vocabulary size mismatch"));
        }
        let mut input = vec![Bpe::BOS as i64];
        input.extend(bpe.encode(prompt).into_iter().map(|x| x as i64));
        if input.len() > config.max_seq_len {
            return Err(invalid("prompt too long for decoder context"));
        }
        let budget = options
            .max_new_tokens
            .min(config.max_seq_len - input.len() + 1);
        let mut cache = KvCache::default();
        let mut rng = Rng::from_seed(options.seed);
        let mut ids = vec![];
        let mut pending = vec![];
        for i in 0..budget {
            let len = input.len();
            let logits = self.run(&Tensor::from_vec_i64(input, [1, len])?, Some(&mut cache))?;
            let scores = logits.tensor().slice(&[Full, Index(-1), Full])?.to_vec()?;
            let remaining = budget - 1 - i;
            let extend = |id| continuation(&pending, bpe.token_bytes(id).ok()?, remaining);
            let id = options.draw(&scores, &mut rng, |id| {
                (id == Bpe::EOS && pending.is_empty()) || extend(id).is_some()
            })?;
            if id == Bpe::EOS {
                break;
            }
            pending = extend(id).ok_or_else(|| invalid("invalid UTF-8 continuation"))?;
            ids.push(id);
            input = vec![id as i64];
        }
        bpe.decode(&ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn temperature_then_top_k_then_nucleus() -> Result<()> {
        let mut s = Sampling::default();
        assert_eq!(s.distribution(&[3., 3., 1.], |_| true)?, [(0, 1.)]);
        s.temperature = 2.;
        let logits = [2. * 4f32.ln(), 2. * 3f32.ln(), 2. * 2f32.ln(), 0.];
        let all = s.distribution(&logits, |_| true)?;
        for (i, p) in all.iter().enumerate() {
            assert!((p.1 - [0.4, 0.3, 0.2, 0.1][i]).abs() < 1e-7);
        }
        s.top_p = 0.72;
        assert_eq!(s.distribution(&logits, |_| true)?.len(), 3);
        s.top_k = 3;
        let kept = s.distribution(&logits, |_| true)?;
        assert_eq!(kept.len(), 2);
        assert!((kept[0].1 - 4. / 7.).abs() < 1e-7);
        let mut rng = Rng::from_seed(12);
        let draws = (0..10000)
            .filter(|_| s.sample(&logits, &mut rng).unwrap() == 0)
            .count();
        assert!((5500..5900).contains(&draws));
        for v in [&[][..], &[f32::NAN], &[f32::INFINITY]] {
            assert!(s.sample(v, &mut rng).is_err());
        }
        for p in [0., 1.01, f32::NAN] {
            assert!(Sampling { top_p: p, ..s }.validate().is_err());
        }
        for t in [-1., f32::INFINITY, f32::NAN] {
            assert!(Sampling {
                temperature: t,
                ..s
            }
            .validate()
            .is_err());
        }
        Ok(())
    }
    #[test]
    fn partial_multibyte_characters_are_budgeted() {
        let bytes = "🌱".as_bytes();
        assert!(continuation(&[], &bytes[..1], 2).is_none());
        let pending = continuation(&[], &bytes[..2], 2).unwrap();
        assert!(continuation(&pending, b"x", 1).is_none());
        assert_eq!(continuation(&pending, &bytes[2..], 0), Some(vec![]));
        assert!(continuation(&[], b"\x1b", 1).is_none());
        assert!(continuation(&[], &[0xed, 0xa0], 1).is_none());
    }
}
