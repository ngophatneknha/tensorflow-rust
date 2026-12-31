//! Next-token batches, gradient accumulation and resumable AdamW training.
use crate::{
    sequence::invalid, Adam, BpeTokenizer as Bpe, DecoderConfig, DecoderOnlyTransformer, Model,
    Optimizer, TokenCrossEntropy,
};
use serde::{Deserialize, Serialize};
use std::{io::Read, path::Path};
use tf_autograd::GradientTape;
use tf_core::{checkpoint::replace_checkpoint, Result, Tensor, TfError};

#[derive(Debug, Clone)]
pub struct TokenBatch {
    pub inputs: Tensor,
    pub targets: Tensor,
}
impl TokenBatch {
    /// Each nonempty line is a document. Long documents are split into
    /// independent windows with one shared boundary token, losing no targets.
    pub fn from_text(
        bpe: &Bpe,
        text: &str,
        context: usize,
        batch_size: usize,
    ) -> Result<Vec<Self>> {
        if context == 0 || batch_size == 0 {
            return Err(invalid("expected positive context and batch size"));
        }
        let mut rows = vec![];
        for line in text.lines().filter(|s| !s.trim().is_empty()) {
            let mut doc = vec![Bpe::BOS];
            doc.extend(bpe.encode(line));
            doc.push(Bpe::EOS);
            for start in (0..doc.len() - 1).step_by(context) {
                rows.push(doc[start..=start.saturating_add(context).min(doc.len() - 1)].to_vec());
            }
        }
        if rows.is_empty() {
            return Err(invalid("no nonblank documents"));
        }
        rows.chunks(batch_size)
            .map(|batch| {
                let t = batch.iter().map(|v| v.len() - 1).max().unwrap();
                let shape = [batch.len(), t];
                let make = |offset| {
                    let mut data = vec![Bpe::PAD as i64; batch.len() * t];
                    for (dest, row) in data.chunks_mut(t).zip(batch) {
                        for (slot, &id) in dest.iter_mut().zip(&row[offset..offset + row.len() - 1])
                        {
                            *slot = id as i64;
                        }
                    }
                    Tensor::from_vec_i64(data, shape)
                };
                Ok(Self {
                    inputs: make(0)?,
                    targets: make(1)?,
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LanguageStep {
    pub loss: f32,
    pub tokens: usize,
    /// Global L2 norm of the token-mean gradient before clipping.
    pub gradient_norm: f64,
    pub clip_scale: f32,
}

pub struct LanguageTrainer {
    model: DecoderOnlyTransformer,
    tokenizer: Bpe,
    optimizer: Adam,
    clip_norm: f32,
}

const LOSS: TokenCrossEntropy = TokenCrossEntropy {
    ignore_id: Some(Bpe::PAD),
};
const DECAY: f32 = 0.01;
const MAX_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    config: DecoderConfig,
    merges: Vec<[usize; 2]>,
    lr: f32,
    step: u64,
    clip_norm: f32,
    parameters: Vec<Parameter>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameter {
    name: String,
    shape: Vec<usize>,
    weights: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}
impl Parameter {
    fn validate(&self, step: u64) -> Result<()> {
        if self.weights.len() != self.m.len()
            || self.weights.len() != self.v.len()
            || self
                .weights
                .iter()
                .chain(&self.m)
                .chain(&self.v)
                .any(|x| !x.is_finite())
            || self.v.iter().any(|&x| x < 0.)
            || (step == 0 && self.m.iter().chain(&self.v).any(|&x| x != 0.))
        {
            return Err(invalid("invalid weights or Adam moments"));
        }
        Ok(())
    }
}
fn file_error(e: impl std::fmt::Display) -> TfError {
    TfError::SerializationError(e.to_string())
}

impl LanguageTrainer {
    pub fn new(tokenizer: Bpe, config: DecoderConfig, lr: f32, clip_norm: f32) -> Result<Self> {
        if tokenizer.vocab_size() != config.vocab_size
            || !lr.is_finite()
            || lr <= 0.
            || !clip_norm.is_finite()
            || clip_norm <= 0.
        {
            return Err(invalid(
                "check tokenizer size, learning rate and clipping threshold",
            ));
        }
        Ok(Self {
            model: DecoderOnlyTransformer::new(config)?,
            tokenizer,
            optimizer: Adam::new(lr).with_weight_decay(DECAY),
            clip_norm,
        })
    }
    pub fn tokenizer(&self) -> &Bpe {
        &self.tokenizer
    }
    /// Runtime selection is intentionally independent of checkpoints.
    pub fn set_acceleration(&mut self, device: Option<tf_core::Device>) -> Result<()> {
        self.model.set_acceleration(device)
    }
    pub fn model(&self) -> &DecoderOnlyTransformer {
        &self.model
    }
    pub fn step(&self) -> u64 {
        self.optimizer.iterations()
    }
    pub fn evaluate(&self, batches: &[TokenBatch]) -> Result<f32> {
        let mut loss = 0f64;
        let mut tokens = 0;
        for batch in batches {
            let (sum, n) =
                LOSS.sum_and_count(&batch.targets, &self.model.logits(&batch.inputs)?)?;
            loss += sum.to_scalar()? as f64;
            tokens += n;
        }
        if tokens == 0 || !loss.is_finite() {
            return Err(invalid("expected nonempty data and finite loss"));
        }
        Ok((loss / tokens as f64) as f32)
    }
    /// Accumulate sums over microbatches, normalize once by active tokens,
    /// then clip the global gradient and apply a single AdamW update.
    pub fn train_step(&mut self, batches: &[TokenBatch]) -> Result<LanguageStep> {
        if batches.is_empty() || self.step() == u64::MAX {
            return Err(invalid("missing batch or step overflow"));
        }
        let vars = self.model.trainable_variables();
        let mut sums: Vec<_> = vars.iter().map(|v| Tensor::zeros(v.shape())).collect();
        let mut loss = 0f64;
        let mut tokens = 0;
        for batch in batches {
            let tape = GradientTape::new();
            let (sum, n) =
                LOSS.sum_and_count(&batch.targets, &self.model.logits(&batch.inputs)?)?;
            loss += sum.to_scalar()? as f64;
            tokens += n;
            for (acc, grad) in sums.iter_mut().zip(tape.gradients_for_vars(&sum, &vars)?) {
                *acc = acc.add(&grad.ok_or_else(|| invalid("missing decoder gradient"))?)?;
            }
        }
        let mut squared = 0f64;
        for g in &sums {
            squared += g.to_vec()?.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
        }
        let gradient_norm = squared.sqrt() / tokens as f64;
        if !gradient_norm.is_finite() || !loss.is_finite() {
            return Err(invalid("non-finite language loss or gradient"));
        }
        let clip_scale = (self.clip_norm as f64 / gradient_norm).min(1.) as f32;
        let updates = sums
            .into_iter()
            .zip(vars)
            .map(|(g, var)| Ok((Some(g.mul_scalar(clip_scale / tokens as f32)?), var)))
            .collect::<Result<Vec<_>>>()?;
        self.optimizer.apply_gradients(&updates)?;
        Ok(LanguageStep {
            loss: (loss / tokens as f64) as f32,
            tokens,
            gradient_norm,
            clip_scale,
        })
    }
    /// Atomically write the tokenizer, decoder and complete optimizer state.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let step = self.step();
        let parameters = self
            .model
            .trainable_variables()
            .into_iter()
            .map(|var| {
                let (m, v) = self.optimizer.moments(&var)?;
                let p = Parameter {
                    name: var.name().into(),
                    shape: var.shape().dims().to_vec(),
                    weights: var.value().to_vec()?,
                    m,
                    v,
                };
                p.validate(step)?;
                Ok(p)
            })
            .collect::<Result<Vec<_>>>()?;
        let data = serde_json::to_vec(&State {
            version: 1,
            config: self.model.config(),
            merges: self.tokenizer.merges().to_vec(),
            step,
            lr: self.optimizer.learning_rate(),
            clip_norm: self.clip_norm,
            parameters,
        })
        .map_err(file_error)?;
        if data.len() as u64 > MAX_BYTES {
            return Err(invalid("checkpoint exceeds 128 MiB"));
        }
        replace_checkpoint(path.as_ref(), &data).map_err(file_error)
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut data = vec![];
        std::fs::File::open(path)
            .map_err(file_error)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut data)
            .map_err(file_error)?;
        if data.len() as u64 > MAX_BYTES {
            return Err(invalid("checkpoint exceeds 128 MiB"));
        }
        let state: State = serde_json::from_slice(&data).map_err(file_error)?;
        // Compare the declared architecture to actual payload sizes before allocation.
        if state.version != 1
            || state.step == u64::MAX
            || state.config.parameters()?
                != state
                    .parameters
                    .iter()
                    .map(|p| p.weights.len())
                    .sum::<usize>()
            || state.parameters.len() != state.config.depth * 9 + 2
            || state.merges.len() + Bpe::PAD + 1 != state.config.vocab_size
        {
            return Err(invalid("unsupported or inconsistent language checkpoint"));
        }
        let bpe = Bpe::from_merges(state.merges)?;
        let mut trainer = Self::new(bpe, state.config, state.lr, state.clip_norm)?;
        for (p, var) in state
            .parameters
            .into_iter()
            .zip(trainer.model.trainable_variables())
        {
            p.validate(state.step)?;
            if p.name != var.name() || p.shape != var.shape().dims() {
                return Err(invalid("parameter name or shape mismatch"));
            }
            var.assign(Tensor::from_vec(p.weights, var.shape())?);
            trainer
                .optimizer
                .restore_moments(state.step, &var, p.m, p.v)?;
        }
        Ok(trainer)
    }
}
