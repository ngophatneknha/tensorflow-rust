//! GPU-resident training of the same decoder architecture as the CPU model.
use crate::{
    embedding::indices, sequence::invalid, BpeTokenizer as Bpe, DecoderConfig,
    DecoderOnlyTransformer, GpuOptimizer, Model, TokenBatch,
};
use tf_autograd::GpuTape;
use tf_core::{GpuIds, GpuPrecision, GpuSession, GpuTensor as T, Result};

mod checkpoint;
mod inference;
pub use inference::{GpuDecodeState, GpuDecoder};

pub struct GpuTokenBatch {
    inputs: GpuIds,
    targets: GpuIds,
    batch: usize,
    time: usize,
}

pub struct GpuLanguageTrainer {
    config: DecoderConfig,
    tokenizer: Bpe,
    precision: GpuPrecision,
    parameters: Vec<T>,
    names: Vec<String>,
    optimizer: GpuOptimizer,
    checkpoint_blocks: bool,
}

fn validate(c: DecoderConfig, bpe: &Bpe) -> Result<()> {
    c.parameters()?;
    if c.width / c.heads > 128 || c.vocab_size != bpe.vocab_size() || c.vocab_size > 1 << 24 {
        return Err(invalid("unsupported head width or tokenizer vocabulary"));
    }
    Ok(())
}

fn block(
    tape: &mut GpuTape,
    x: &T,
    layer: &[T; 9],
    p: GpuPrecision,
    batch: usize,
    heads: usize,
) -> Result<T> {
    // Order matches DecoderOnlyTransformer::trainable_variables.
    let [attn, q, k, v, out, ff, gate, up, down] = layer;
    let norm = tape.rms_norm(x, attn)?;
    let mut heads = |w: &T, rotate| {
        let y = tape.project(&norm, w, p, false)?;
        tape.split_heads(&y, batch, heads, rotate)
    };
    let (q, k, v) = (heads(q, true)?, heads(k, true)?, heads(v, false)?);
    let attended = tape.flash_attention(&q, &k, &v, true)?;
    let merged = tape.merge_heads(&attended)?;
    let delta = tape.project(&merged, out, p, false)?;
    let h = tape.add(x, &delta)?;
    let norm = tape.rms_norm(&h, ff)?;
    let gate = tape.project(&norm, gate, p, false)?;
    let gate = tape.silu(&gate)?;
    let up = tape.project(&norm, up, p, false)?;
    let gated = tape.mul(&gate, &up)?;
    let delta = tape.project(&gated, down, p, false)?;
    tape.add(&h, &delta)
}

impl GpuLanguageTrainer {
    /// Recompute each block in reverse mode. This execution setting is
    /// independent of persisted model and optimizer state.
    pub fn set_gradient_checkpointing(&mut self, enabled: bool) {
        self.checkpoint_blocks = enabled;
    }
    pub fn new(
        s: &GpuSession,
        tokenizer: Bpe,
        config: DecoderConfig,
        precision: GpuPrecision,
        optimizer: GpuOptimizer,
    ) -> Result<Self> {
        validate(config, &tokenizer)?;
        Self::from_cpu(
            s,
            tokenizer,
            &DecoderOnlyTransformer::new(config)?,
            precision,
            optimizer,
        )
    }
    /// Copy a CPU model once. Training always starts with an unused optimizer.
    pub fn from_cpu(
        s: &GpuSession,
        tokenizer: Bpe,
        model: &DecoderOnlyTransformer,
        precision: GpuPrecision,
        optimizer: GpuOptimizer,
    ) -> Result<Self> {
        let config = model.config();
        validate(config, &tokenizer)?;
        s.validate_precision(precision)?;
        if optimizer.step() != 0 {
            return Err(invalid("expected a fresh optimizer"));
        }
        let vars = model.trainable_variables();
        let names = vars.iter().map(|v| v.name().to_owned()).collect();
        let parameters = vars
            .iter()
            .map(|v| s.upload(&v.value()))
            .collect::<Result<_>>()?;
        Ok(Self {
            config,
            tokenizer,
            precision,
            parameters,
            names,
            optimizer,
            checkpoint_blocks: false,
        })
    }
    pub fn config(&self) -> DecoderConfig {
        self.config
    }
    pub fn precision(&self) -> GpuPrecision {
        self.precision
    }
    pub fn tokenizer(&self) -> &Bpe {
        &self.tokenizer
    }
    pub fn parameters(&self) -> &[T] {
        &self.parameters
    }
    pub fn optimizer(&self) -> &GpuOptimizer {
        &self.optimizer
    }
    pub fn step(&self) -> u64 {
        self.optimizer.step()
    }

    /// Explicit readback for generation with the CPU decoder.
    pub fn to_cpu(&self) -> Result<DecoderOnlyTransformer> {
        let model = DecoderOnlyTransformer::new(self.config)?;
        for (v, p) in model.trainable_variables().iter().zip(&self.parameters) {
            v.assign(p.download()?);
        }
        Ok(model)
    }
    pub fn upload(&self, data: &TokenBatch) -> Result<GpuTokenBatch> {
        let &[batch, time] = data.inputs.dims() else {
            return Err(invalid("expected [batch,time] tokens"));
        };
        if data.targets.dims() != [batch, time] || time > self.config.max_seq_len {
            return Err(invalid("invalid targets or context length"));
        }
        let s = self.parameters[0].session();
        let v = self.config.vocab_size;
        let x = indices(&data.inputs, v)?;
        let y = indices(&data.targets, v)?;
        if y.iter().all(|&i| i == Bpe::PAD) {
            return Err(invalid("no active targets"));
        }
        Ok(GpuTokenBatch {
            inputs: s.token_ids(&x, v, None)?,
            targets: s.token_ids(&y, v, Some(Bpe::PAD))?,
            batch,
            time,
        })
    }
    /// Return `[batch,time,vocabulary]` scores. All projections use the same
    /// operand precision, including the transpose of the tied table.
    pub fn logits(&self, tape: &mut GpuTape, data: &GpuTokenBatch) -> Result<T> {
        let c = self.config;
        if data.time > c.max_seq_len {
            return Err(invalid("context length exceeded"));
        }
        let p = self.precision;
        let table = &self.parameters[0];
        let mut x = tape.embedding(table, &data.inputs)?;
        let (last, blocks) = self.parameters[1..].split_last().unwrap();
        for layer in blocks.as_chunks::<9>().0 {
            let batch = data.batch;
            x = if self.checkpoint_blocks {
                let mut args = Vec::with_capacity(10);
                args.push(x);
                args.extend_from_slice(layer);
                tape.checkpoint(&args, move |inner, inputs| {
                    let (x, weights) = inputs.split_first().unwrap();
                    block(inner, x, weights.try_into().unwrap(), p, batch, c.heads)
                })?
            } else {
                block(tape, &x, layer, p, batch, c.heads)?
            };
        }
        let x = tape.rms_norm(&x, last)?;
        let logits = tape.project(&x, table, p, true)?;
        tape.reshape(&logits, [data.batch, data.time, c.vocab_size])
    }
    pub fn loss(&self, tape: &mut GpuTape, data: &GpuTokenBatch) -> Result<T> {
        let logits = self.logits(tape, data)?;
        let flat = tape.reshape(&logits, [data.batch * data.time, self.config.vocab_size])?;
        tape.token_loss(&flat, &data.targets)
    }
    /// One full forward, reverse and optimizer step. Returns the pre-update loss on device.
    pub fn train_step(&mut self, data: &GpuTokenBatch) -> Result<T> {
        let mut tape = GpuTape::new();
        let loss = self.loss(&mut tape, data)?;
        let grads = tape.backward(&loss)?;
        self.optimizer.apply(&mut self.parameters, &grads)?;
        Ok(loss)
    }
}
