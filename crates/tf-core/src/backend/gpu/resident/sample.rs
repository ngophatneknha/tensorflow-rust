use super::*;

/// A single-stream GPU sampler with a finite-state token filter.
pub struct GpuSampler {
    transitions: GpuTensor,
    history: GpuTensor,
    eos: usize,
    step: usize,
    capacity: usize,
    vocab: usize,
}
impl GpuSampler {
    /// Each state has one entry per token. None forbids that token. A valid
    /// entry specifies the next state and a minimum remaining budget (0..=3).
    pub fn new(
        s: &GpuSession,
        table: &[Vec<Option<(usize, usize)>>],
        eos: usize,
        capacity: usize,
    ) -> Result<Self> {
        let vocab = table.first().map_or(0, Vec::len);
        if eos >= vocab || vocab > 1024 || table.len() > 4096 || capacity == 0 || capacity > 1 << 24
        {
            return Err(fail("invalid sampler dimensions (vocabulary limit 1024)"));
        }
        let mut values = vec![];
        for row in table {
            if row.len() != vocab {
                return Err(fail("inconsistent token filter"));
            }
            for &entry in row {
                values.push(match entry {
                    None => -1.,
                    Some((state, need)) if state < table.len() && need <= 3 => {
                        (state * 4 + need) as f32
                    }
                    _ => return Err(fail("invalid sampler transition")),
                });
            }
        }
        let transitions = s.upload(&Tensor::from_vec(values, [table.len(), vocab])?)?;
        Ok(Self {
            transitions,
            history: s.zeros([capacity + 1])?,
            eos,
            step: 0,
            capacity,
            vocab,
        })
    }
    /// Sample from the final row, returning a device index for the next embedding.
    pub fn draw(
        &mut self,
        logits: &GpuTensor,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        uniform: f32,
    ) -> Result<GpuIds> {
        if logits.dims().last() != Some(&self.vocab)
            || self.step >= self.capacity
            || !temperature.is_finite()
            || temperature < 0.
            || !(top_p > 0. && top_p <= 1.)
            || !(0.0..1.0).contains(&uniform)
        {
            return Err(fail("invalid sampler arguments or exhausted budget"));
        }
        let s = self.history.session();
        let next = s.output([1])?;
        let k = if top_k == 0 {
            self.vocab
        } else {
            top_k.min(self.vocab)
        };
        s.dispatch(
            if temperature == 0. {
                &s.0.greedy
            } else {
                &s.0.sample
            },
            &[logits, &self.transitions],
            &[
                self.vocab as u32,
                self.step as u32,
                self.capacity as u32,
                self.eos as u32,
                temperature.to_bits(),
                k as u32,
                top_p.to_bits(),
                uniform.to_bits(),
                (logits.numel() - self.vocab) as u32,
            ],
            &[&self.history, &next],
            [1; 3],
        )?;
        self.step += 1;
        Ok(GpuIds::single(next, self.vocab))
    }
    /// One explicit transfer for the sequence. Stop before the first EOS.
    pub fn finish(self) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        for &x in &self.history.download()?.to_vec()?[..self.step] {
            if x < 0. {
                return Err(fail("no valid token or non-finite logits"));
            }
            if x as usize == self.eos {
                break;
            }
            ids.push(x as usize);
        }
        Ok(ids)
    }
}
