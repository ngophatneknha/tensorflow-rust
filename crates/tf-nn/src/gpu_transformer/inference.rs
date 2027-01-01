//! Immutable inference weights and request-local device caches.
use super::*;
use crate::{generation::continuation, Sampling};
use tf_core::{GpuKvCache, GpuMatrix, GpuQuantizedMatrix, GpuSampler, Quantization, Rng};

enum Projection {
    Float(GpuMatrix, GpuPrecision, bool),
    Quantized(GpuQuantizedMatrix),
}
impl Projection {
    fn apply(&self, x: &T) -> Result<T> {
        match self {
            Self::Float(w, p, transpose) => x.matrix(*p)?.matmul(w, false, *transpose),
            Self::Quantized(w) => w.matmul(x),
        }
    }
    fn bytes(&self) -> u64 {
        match self {
            Self::Float(w, ..) => w.storage_bytes(),
            Self::Quantized(w) => w.storage_bytes(),
        }
    }
}
struct Layer {
    attention: T,
    ff: T,
    projections: [Projection; 7],
}

/// Frozen snapshot. Quantized projections do not retain their source matrices.
pub struct GpuDecoder {
    session: GpuSession,
    cfg: DecoderConfig,
    bpe: Bpe,
    layers: Vec<Layer>,
    scale: T,
    table: Option<T>,
    output: Projection,
}

impl GpuLanguageTrainer {
    pub fn decoder(&self, quantization: Option<Quantization>) -> Result<GpuDecoder> {
        let weight = |w: &T, transpose: bool| -> Result<Projection> {
            Ok(match quantization {
                Some(bits) => Projection::Quantized(w.quantize(bits, transpose)?),
                None => Projection::Float(w.matrix(self.precision)?, self.precision, transpose),
            })
        };
        let table = &self.parameters[0];
        let (scale, blocks) = self.parameters[1..].split_last().unwrap();
        let mut layers = Vec::with_capacity(self.config.depth);
        for [attention, q, k, v, o, ff, g, u, d] in blocks.as_chunks::<9>().0 {
            layers.push(Layer {
                attention: attention.clone(),
                ff: ff.clone(),
                projections: [
                    weight(q, false)?,
                    weight(k, false)?,
                    weight(v, false)?,
                    weight(o, false)?,
                    weight(g, false)?,
                    weight(u, false)?,
                    weight(d, false)?,
                ],
            });
        }
        Ok(GpuDecoder {
            session: table.session().clone(),
            cfg: self.config,
            bpe: self.tokenizer.clone(),
            layers,
            scale: scale.clone(),
            table: quantization.is_none().then(|| table.clone()),
            output: weight(table, true)?,
        })
    }
}

/// One independent stream. Its borrow prevents mixing caches across snapshots.
pub struct GpuDecodeState<'a> {
    model: &'a GpuDecoder,
    layers: Vec<GpuKvCache>,
    capacity: usize,
}
impl GpuDecodeState<'_> {
    pub fn position(&self) -> usize {
        self.layers[0].position()
    }
    pub fn reset(&mut self) {
        for cache in &mut self.layers {
            cache.reset();
        }
    }
    /// Append a nonempty chunk and return its logits in `[tokens,vocabulary]` order.
    pub fn append(&mut self, tokens: &[usize]) -> Result<T> {
        let ids = self
            .model
            .session
            .token_ids(tokens, self.model.cfg.vocab_size, None)?;
        self.push(&ids)
    }
    fn push(&mut self, ids: &GpuIds) -> Result<T> {
        if ids.count() > self.capacity - self.position() {
            return Err(invalid("decode context exhausted"));
        }
        let result = self.forward(ids);
        if result.is_err() {
            self.reset();
        }
        result
    }
    fn forward(&mut self, ids: &GpuIds) -> Result<T> {
        let m = self.model;
        let mut x = match (&m.table, &m.output) {
            (Some(table), _) => table.embedding(ids)?,
            (None, Projection::Quantized(w)) => w.embedding(ids)?,
            _ => unreachable!(),
        };
        let offset = self.position();
        for (layer, cache) in m.layers.iter().zip(&mut self.layers) {
            let [q, k, v, out, gate, up, down] = &layer.projections;
            let norm = x.rms_norm(&layer.attention)?;
            let split = |w: &Projection, rotate| {
                w.apply(&norm)?
                    .split_heads_at(1, m.cfg.heads, rotate, offset)
            };
            let y = cache.attend(&split(q, true)?, &split(k, true)?, &split(v, false)?)?;
            let h = x.add(&out.apply(&y.merge_heads(false)?)?)?;
            let norm = h.rms_norm(&layer.ff)?;
            let ff = gate.apply(&norm)?.silu()?.mul(&up.apply(&norm)?)?;
            x = h.add(&down.apply(&ff)?)?;
        }
        m.output.apply(&x.rms_norm(&m.scale)?)
    }
}

// Incomplete UTF-8 suffixes with identical legal continuations share a state.
// C2 is separate because U+0080..U+009F are excluded by the text policy.
const PREFIXES: [&[u8]; 9] = [
    &[],
    &[0xc2],
    &[0xc3],
    &[0xe0],
    &[0xe1],
    &[0xed],
    &[0xf0],
    &[0xf1],
    &[0xf4],
];
fn transition(pending: &[u8], bytes: &[u8]) -> Option<(usize, usize)> {
    let tail = continuation(pending, bytes, 3)?;
    let Some(&lead) = tail.first() else {
        return Some((0, 0));
    };
    let need = lead.leading_ones() as usize - tail.len();
    let state = match (need, lead) {
        (1, 0xc2) => 1,
        (1, _) => 2,
        (2, 0xe0) => 3,
        (2, 0xed) => 5,
        (2, _) => 4,
        (3, 0xf0) => 6,
        (3, 0xf4) => 8,
        (3, _) => 7,
        _ => return None,
    };
    Some((state, need))
}
impl GpuDecoder {
    pub fn start(&self, capacity: usize) -> Result<GpuDecodeState<'_>> {
        let c = self.cfg;
        if capacity == 0 || capacity > c.max_seq_len {
            return Err(invalid("invalid KV cache capacity"));
        }
        let layers = (0..c.depth)
            .map(|_| GpuKvCache::new(&self.session, c.heads, capacity, c.width / c.heads))
            .collect::<Result<_>>()?;
        Ok(GpuDecodeState {
            model: self,
            layers,
            capacity,
        })
    }
    /// Weight buffers including scales and any separate FP32 embedding.
    pub fn weight_bytes(&self) -> u64 {
        let norms = (self.cfg.depth * 2 + 1) * self.cfg.width * 4;
        let extra = match &self.output {
            Projection::Float(_, p, _) if *p != GpuPrecision::F32 => {
                self.cfg.vocab_size * self.cfg.width * 4
            }
            _ => 0,
        };
        (norms + extra) as u64
            + self.output.bytes()
            + self
                .layers
                .iter()
                .flat_map(|l| l.projections.iter())
                .map(Projection::bytes)
                .sum::<u64>()
    }
    /// Encode once, keep token selection and feedback on device, and download
    /// the generated IDs once. EOS masks the remainder of the fixed dispatch budget.
    pub fn generate(&self, prompt: &str, options: Sampling) -> Result<String> {
        options.validate()?;
        let mut tokens = vec![Bpe::BOS];
        tokens.extend(self.bpe.encode(prompt));
        if tokens.len() > self.cfg.max_seq_len {
            return Err(invalid("prompt exceeds context"));
        }
        let budget = options
            .max_new_tokens
            .min(self.cfg.max_seq_len - tokens.len() + 1);
        if budget == 0 {
            return Ok(String::new());
        }
        if self.cfg.vocab_size > 1024 {
            return Err(invalid(
                "GPU sampling supports up to 1024 tokens in the vocabulary",
            ));
        }
        let table: Vec<Vec<_>> = PREFIXES
            .iter()
            .map(|prefix| {
                (0..self.cfg.vocab_size)
                    .map(|id| {
                        if id == Bpe::EOS && prefix.is_empty() {
                            return Some((0, 0));
                        }
                        transition(prefix, self.bpe.token_bytes(id).ok()?)
                    })
                    .collect()
            })
            .collect();
        let mut sampler = GpuSampler::new(&self.session, &table, Bpe::EOS, budget)?;
        let mut state = self.start(tokens.len() + budget - 1)?;
        let mut rng = Rng::from_seed(options.seed);
        let mut logits = state.append(&tokens)?;
        for i in 0..budget {
            let uniform = (rng.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
            let next = sampler.draw(
                &logits,
                options.temperature,
                options.top_k,
                options.top_p,
                uniform,
            )?;
            if i + 1 < budget {
                logits = state.push(&next)?;
            }
        }
        self.bpe.decode(&sampler.finish()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn token_filter_matches_utf8_across_boundaries() {
        for word in [
            "Việt",
            "🌱",
            "一",
            "\u{10ffff}",
            "\u{80}",
            "\u{800}",
            "\u{d7ff}",
            "\u{10000}",
        ] {
            let mut state = 0;
            let mut tail = Vec::new();
            for &byte in word.as_bytes() {
                for b in 0..=255 {
                    for left in 0..=3 {
                        let actual =
                            transition(PREFIXES[state], &[b]).is_some_and(|(_, need)| need <= left);
                        assert_eq!(actual, continuation(&tail, &[b], left).is_some());
                    }
                }
                let Some(next) = continuation(&tail, &[byte], 3) else {
                    break;
                };
                tail = next;
                state = transition(PREFIXES[state], &[byte]).unwrap().0;
            }
        }
    }
}
