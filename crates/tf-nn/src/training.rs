//! Optimizer adapters and validation-based early stopping.
use crate::{sequence::invalid, Adam, FitOptions, Loss, Model, Optimizer, SummaryWriter};
use tf_autograd::{TrackedTensor, Variable};
use tf_core::{Result, Tensor};

/// Explicit interface to Adam's decoupled weight decay.
#[derive(Debug, Clone)]
pub struct AdamW(Adam);
impl AdamW {
    pub fn new(lr: f32, decay: f32) -> Result<Self> {
        if !lr.is_finite()
            || lr <= 0.
            || !decay.is_finite()
            || decay < 0.
            || !(lr * decay).is_finite()
        {
            return Err(invalid(
                "AdamW requires positive learning rate and nonnegative decay",
            ));
        }
        Ok(Self(Adam::new(lr).with_weight_decay(decay)))
    }
}
impl Optimizer for AdamW {
    fn name(&self) -> &'static str {
        "AdamW"
    }
    fn learning_rate(&self) -> f32 {
        self.0.learning_rate()
    }
    fn set_learning_rate(&mut self, lr: f32) {
        self.0.set_learning_rate(lr)
    }
    fn apply_gradients(&mut self, updates: &[(Option<Tensor>, Variable)]) -> Result<()> {
        self.0.apply_gradients(updates)
    }
}

/// Linear warmup, then cosine decay inclusive of both peak and floor.
/// The rate stays at the floor after the planned optimizer updates.
#[derive(Debug, Clone)]
pub struct Scheduled<O> {
    inner: O,
    peak: f32,
    floor: f32,
    warmup: usize,
    steps: usize,
    step: usize,
}
impl<O: Optimizer> Scheduled<O> {
    pub fn cosine(inner: O, warmup: usize, steps: usize, floor: f32) -> Result<Self> {
        let peak = inner.learning_rate();
        if !peak.is_finite()
            || peak <= 0.
            || !(0.0..=peak).contains(&floor)
            || steps.saturating_sub(warmup) < 2
        {
            return Err(invalid(
                "cosine requires 0 <= floor <= peak and at least two post-warmup steps",
            ));
        }
        Ok(Self {
            inner,
            peak,
            floor,
            warmup,
            steps,
            step: 0,
        })
    }
    pub fn rate_at(&self, step: usize) -> f32 {
        if step < self.warmup {
            return self.peak * ((step + 1) as f32 / self.warmup as f32);
        }
        if step >= self.steps - 1 {
            return self.floor;
        }
        let t = (step - self.warmup) as f32 / (self.steps - self.warmup - 1) as f32;
        self.floor + (self.peak - self.floor) * (0.5 + 0.5 * (std::f32::consts::PI * t).cos())
    }
}
impl<O: Optimizer> Optimizer for Scheduled<O> {
    fn name(&self) -> &'static str {
        "Scheduled"
    }
    fn learning_rate(&self) -> f32 {
        self.inner.learning_rate()
    }
    fn set_learning_rate(&mut self, lr: f32) {
        self.peak = lr;
        self.inner.set_learning_rate(lr)
    }
    fn apply_gradients(&mut self, updates: &[(Option<Tensor>, Variable)]) -> Result<()> {
        if !self.peak.is_finite() || self.peak < self.floor {
            return Err(invalid("invalid peak learning rate"));
        }
        self.inner.set_learning_rate(self.rate_at(self.step));
        self.inner.apply_gradients(updates)?;
        self.step = self.step.saturating_add(1);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EarlyStopping {
    pub patience: usize,
    pub min_delta: f32,
}
#[derive(Debug, Default)]
pub struct ValidationHistory {
    pub training: Vec<f32>,
    pub validation: Vec<f32>,
    /// One-based index of the restored epoch.
    pub best_epoch: usize,
}
type Samples<'a> = (&'a [Tensor], &'a [Tensor]);

fn validation_loss(model: &impl Model, (x, y): Samples<'_>, loss: &dyn Loss) -> Result<f32> {
    let pred = model.predict(x)?;
    if pred.len() != y.len() || y.is_empty() {
        return Err(invalid("expected one validation target per output"));
    }
    let mut total = 0.;
    for (p, t) in pred.into_iter().zip(y) {
        total += loss.compute(t, &TrackedTensor::constant(p))?.to_scalar()?;
    }
    if !total.is_finite() {
        return Err(invalid("non-finite validation loss"));
    }
    Ok(total)
}

impl EarlyStopping {
    /// Minimize validation loss. Restore model state including moving statistics,
    /// but leave the optimizer at its final step.
    pub fn fit(
        &self,
        model: &impl Model,
        train: Samples<'_>,
        validation: Samples<'_>,
        loss: &dyn Loss,
        optimizer: &mut dyn Optimizer,
        mut options: FitOptions<'_>,
    ) -> Result<ValidationHistory> {
        if self.patience == 0
            || self.min_delta < 0.
            || !self.min_delta.is_finite()
            || options.epochs == 0
        {
            return Err(invalid(
                "positive epochs and patience and nonnegative min_delta required",
            ));
        }
        let n = validation
            .0
            .first()
            .and_then(|x| x.dims().first())
            .copied()
            .unwrap_or(0);
        if n == 0
            || validation
                .0
                .iter()
                .chain(validation.1)
                .any(|v| v.dims().first() != Some(&n))
        {
            return Err(invalid("invalid validation sample counts"));
        }
        // Check target shapes before applying any updates.
        validation_loss(model, validation, loss)?;
        let vars = model.checkpoint_variables();
        let mut best = f32::INFINITY;
        let mut saved = Vec::new();
        let mut history = ValidationHistory::default();
        let mut writer = options.log_dir.take().map(SummaryWriter::new).transpose()?;
        let verbose = options.verbose;
        options.verbose = false;
        let epochs = options.epochs;
        options.epochs = 1;
        for epoch in 1..=epochs {
            let value = *model
                .fit(train.0, train.1, loss, optimizer, options)?
                .losses
                .first()
                .ok_or_else(|| invalid("model returned no training loss"))?;
            let score = validation_loss(model, validation, loss)?;
            if !value.is_finite() {
                return Err(invalid("non-finite training loss"));
            }
            history.training.push(value);
            history.validation.push(score);
            if let Some(writer) = &mut writer {
                writer.scalar("train/loss", value, epoch as u64)?;
                writer.scalar("validation/loss", score, epoch as u64)?;
                writer.flush()?;
            }
            if verbose {
                println!("epoch={epoch} loss={value:.6} validation={score:.6}");
            }
            if score < best - self.min_delta {
                best = score;
                saved = vars.iter().map(Variable::value).collect();
                history.best_epoch = epoch;
            } else if epoch - history.best_epoch >= self.patience {
                break;
            }
        }
        for (v, t) in vars.iter().zip(saved) {
            v.assign(t);
        }
        Ok(history)
    }
}
