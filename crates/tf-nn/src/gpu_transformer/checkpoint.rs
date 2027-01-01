//! Portable snapshots use host files only at an explicit save/load boundary.
use super::*;
use serde::{Deserialize, Serialize};
use std::{io::Read, path::Path};
use tf_core::{checkpoint::replace_checkpoint, Tensor, TfError, UpdateRule};

const LIMIT: u64 = 128 * 1024 * 1024;
const FORMAT: &str = "tf-rs/gpu-decoder/1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    format: String,
    config: DecoderConfig,
    precision: GpuPrecision,
    merges: Vec<[usize; 2]>,
    rule: UpdateRule,
    step: u64,
    parameters: Vec<Parameter>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameter {
    name: String,
    shape: Vec<usize>,
    weights: Vec<f32>,
    slots: Vec<Vec<f32>>,
}
impl Parameter {
    fn validate(&self, rule: UpdateRule, step: u64) -> Result<()> {
        let count = match (step, rule) {
            (0, _) => 0,
            (_, UpdateRule::Sgd { .. }) => 1,
            (_, UpdateRule::AdamW { .. }) => 2,
        };
        if self.slots.len() != count
            || self.slots.iter().any(|s| s.len() != self.weights.len())
            || self
                .weights
                .iter()
                .chain(self.slots.iter().flatten())
                .any(|x| !x.is_finite())
            || self.slots.get(1).is_some_and(|v| v.iter().any(|&x| x < 0.))
        {
            return Err(invalid("invalid parameter or optimizer state"));
        }
        Ok(())
    }
}
fn error(e: impl std::fmt::Display) -> TfError {
    TfError::SerializationError(e.to_string())
}

impl GpuLanguageTrainer {
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut parameters = Vec::with_capacity(self.parameters.len());
        let read = |x: &T| x.download()?.to_vec();
        for (i, x) in self.parameters.iter().enumerate() {
            let p = Parameter {
                name: self.names[i].clone(),
                shape: x.dims().to_vec(),
                weights: read(x)?,
                slots: self
                    .optimizer
                    .slots(i)
                    .unwrap_or_default()
                    .iter()
                    .map(read)
                    .collect::<Result<_>>()?,
            };
            p.validate(self.optimizer.rule, self.step())?;
            parameters.push(p);
        }
        let state = State {
            format: FORMAT.into(),
            config: self.config,
            precision: self.precision,
            merges: self.tokenizer.merges().to_vec(),
            rule: self.optimizer.rule,
            step: self.step(),
            parameters,
        };
        let bytes = serde_json::to_vec(&state).map_err(error)?;
        if bytes.len() as u64 > LIMIT {
            return Err(invalid("checkpoint exceeds 128 MiB"));
        }
        replace_checkpoint(path.as_ref(), &bytes).map_err(error)
    }

    /// Validate the complete host snapshot before uploading any weights.
    pub fn load(s: &GpuSession, path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_precision(s, path, None)
    }

    /// Override the saved operand precision explicitly when moving to another adapter.
    pub fn load_with_precision(
        s: &GpuSession,
        path: impl AsRef<Path>,
        precision: Option<GpuPrecision>,
    ) -> Result<Self> {
        let mut bytes = vec![];
        std::fs::File::open(path)
            .map_err(error)?
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(error)?;
        if bytes.len() as u64 > LIMIT {
            return Err(invalid("checkpoint exceeds 128 MiB"));
        }
        let mut state: State = serde_json::from_slice(&bytes).map_err(error)?;
        if let Some(p) = precision {
            state.precision = p;
        }
        let c = state.config;
        if state.format != FORMAT
            || state.step == u64::MAX
            || c.parameters()?
                != state
                    .parameters
                    .iter()
                    .map(|p| p.weights.len())
                    .sum::<usize>()
            || state.parameters.len() != 9 * c.depth + 2
            || c.vocab_size != state.merges.len() + Bpe::PAD + 1
        {
            return Err(invalid("unsupported or inconsistent GPU checkpoint"));
        }
        let tokenizer = Bpe::from_merges(state.merges)?;
        validate(c, &tokenizer)?;
        s.validate_precision(state.precision)?;
        let mut optimizer = GpuOptimizer::new(state.rule)?;
        let model = DecoderOnlyTransformer::new(c)?;
        for (p, v) in state.parameters.iter().zip(model.trainable_variables()) {
            if p.name != v.name()
                || p.shape != v.shape().dims()
                || p.weights.len() != v.shape().numel()
            {
                return Err(invalid("parameter layout mismatch"));
            }
            p.validate(state.rule, state.step)?;
        }
        let mut names = vec![];
        let mut parameters = vec![];
        optimizer.step = state.step;
        for p in state.parameters {
            let upload = |values| s.upload(&Tensor::from_vec(values, p.shape.clone())?);
            let weight = upload(p.weights)?;
            if state.step > 0 {
                let slots = p.slots.into_iter().map(upload).collect::<Result<_>>()?;
                optimizer.states.push((weight.id(), slots));
            }
            names.push(p.name);
            parameters.push(weight);
        }
        Ok(Self {
            config: c,
            tokenizer,
            precision: state.precision,
            parameters,
            names,
            optimizer,
            checkpoint_blocks: false,
        })
    }
}
