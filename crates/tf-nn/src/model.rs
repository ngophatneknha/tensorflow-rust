use crate::data::{epoch_indices, for_batches};
use crate::layers::Layer;
use crate::losses::{class_indices, Loss};
use crate::optimizers::Optimizer;
use crate::tensorboard::SummaryWriter;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use tf_autograd::{GradientTape, TrackedTensor, Variable};
use tf_core::{Result, Tensor, TensorData, TfError};

/// Per-epoch training history.
#[derive(Debug, Clone, Default)]
pub struct History {
    pub losses: Vec<f32>,
}

/// Serializable checkpoint bundle for model weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub format_version: u32,
    pub variables: Vec<(String, TensorData)>,
}

// Build a complete file next to the destination so a write error cannot
// truncate the previous checkpoint. Only remove files we created ourselves.
fn replace_checkpoint(path: &Path, contents: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_file_name(format!(".tf-{}-{id}.tmp", std::process::id()));
        if temp == path {
            continue;
        }
        let mut file = match options.open(&temp) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            other => other?,
        };
        let written = file.write_all(contents).and_then(|()| file.sync_all());
        drop(file);
        let result = written.and_then(|()| fs::rename(&temp, path));
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        return result;
    }
}

// Variable::new uses a process-local numeric ID. Such variables are matched
// by position, whereas explicitly named weights must agree across models.
fn generated_name(name: &str) -> bool {
    name.strip_prefix("Variable:")
        .is_some_and(|id| id.parse::<u64>().is_ok())
}

/// Sequential stack of layers (mirrors `tf.keras.Sequential`).
pub struct Sequential {
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    pub fn add<L: Layer + 'static>(&mut self, layer: L) -> &mut Self {
        self.layers.push(Box::new(layer));
        self
    }

    pub fn add_boxed(&mut self, layer: Box<dyn Layer>) -> &mut Self {
        self.layers.push(layer);
        self
    }

    /// Remove and return the last layer, if present.
    pub fn pop(&mut self) -> Option<Box<dyn Layer>> {
        self.layers.pop()
    }

    pub fn layers(&self) -> &[Box<dyn Layer>] {
        &self.layers
    }

    /// Forward pass through all layers.
    pub fn forward(&self, input: &TrackedTensor, training: bool) -> Result<TrackedTensor> {
        let mut x = input.clone();
        for layer in &self.layers {
            x = layer.call(&x, training)?;
        }
        Ok(x)
    }

    /// Inference forward pass without gradient tracking (`model.predict(x)`).
    pub fn predict(&self, input: &Tensor) -> Result<Tensor> {
        let x = TrackedTensor::constant(input.clone());
        Ok(self.forward(&x, false)?.into_tensor())
    }

    /// Collect all trainable variables across all layers in order.
    pub fn trainable_variables(&self) -> Vec<Variable> {
        let mut seen = HashSet::new();
        self.layers
            .iter()
            .flat_map(|l| l.trainable_variables())
            .filter(|v| v.is_trainable() && seen.insert(v.id()))
            .collect()
    }

    /// Total number of trainable scalar parameters.
    pub fn count_params(&self) -> usize {
        Model::count_params(self)
    }

    /// Keras-style model summary table.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        out.push_str("Model: \"sequential\"\n");
        out.push_str("_______________________________________________________________\n");
        out.push_str(&format!(
            "{:<30} {:<16} {:>14}\n",
            "Layer (name)", "Type", "Param #"
        ));
        out.push_str("===============================================================\n");
        for layer in &self.layers {
            out.push_str(&format!(
                "{:<30} {:<16} {:>14}\n",
                layer.name(),
                layer.layer_type(),
                layer.param_count()
            ));
        }
        out.push_str("===============================================================\n");
        out.push_str(&format!(
            "Total trainable params: {}\n",
            self.count_params()
        ));
        out
    }

    /// Perform a single training step on `(x_batch, y_batch)` and return the scalar loss.
    pub fn train_step(
        &self,
        x_batch: &Tensor,
        y_batch: &Tensor,
        loss_fn: &dyn Loss,
        optimizer: &mut dyn Optimizer,
    ) -> Result<f32> {
        Model::train_step(
            self,
            std::slice::from_ref(x_batch),
            std::slice::from_ref(y_batch),
            loss_fn,
            optimizer,
        )
    }

    /// High-level training loop (mirrors `model.fit(...)`).
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        &self,
        x: &Tensor,
        y: &Tensor,
        loss_fn: &dyn Loss,
        optimizer: &mut dyn Optimizer,
        epochs: usize,
        batch_size: usize,
        shuffle: bool,
        verbose: bool,
    ) -> Result<History> {
        Model::fit(
            self,
            std::slice::from_ref(x),
            std::slice::from_ref(y),
            loss_fn,
            optimizer,
            FitOptions {
                epochs,
                batch_size,
                shuffle,
                verbose,
                ..Default::default()
            },
        )
    }

    /// Evaluate loss on a dataset.
    pub fn evaluate_loss(&self, x: &Tensor, y: &Tensor, loss_fn: &dyn Loss) -> Result<f32> {
        let preds = self.forward(&TrackedTensor::constant(x.clone()), false)?;
        loss_fn.compute(y, &preds)?.to_scalar()
    }

    /// Binary probabilities `[N]` or `[N, 1]` use a strict 0.5 threshold.
    /// Multiclass logits/probabilities `[N, C]` accept sparse or one-hot labels.
    pub fn evaluate_accuracy(&self, x: &Tensor, y: &Tensor) -> Result<f32> {
        let preds = self.predict(x)?;
        let (batch, classes) = match preds.dims() {
            &[n] | &[n, 1] => (n, 1),
            &[n, c] if c > 1 => (n, c),
            _ => {
                return Err(TfError::InvalidArgument(
                    "accuracy expects [N] or [N, C] scores".into(),
                ))
            }
        };
        let scores = preds.to_vec_f64()?;
        if scores
            .iter()
            .any(|v| !v.is_finite() || (classes == 1 && !(0.0..=1.0).contains(v)))
        {
            return Err(TfError::InvalidArgument(
                "accuracy requires finite scores and binary probabilities in [0, 1]".into(),
            ));
        }
        let predicted: Vec<usize> = if classes == 1 {
            scores.iter().map(|&p| usize::from(p > 0.5)).collect()
        } else {
            scores
                .chunks_exact(classes)
                .map(|row| {
                    (1..classes).fold(0, |best, i| if row[i] > row[best] { i } else { best })
                })
                .collect()
        };
        let expected = if classes > 1 && y.dims() == [batch, classes] {
            let labels = y.to_vec_f64()?;
            labels
                .chunks_exact(classes)
                .map(|row| {
                    if row.iter().any(|&v| v != 0. && v != 1.)
                        || row.iter().filter(|&&v| v == 1.).count() != 1
                    {
                        return Err(TfError::InvalidArgument(
                            "expected a one-hot label per row".into(),
                        ));
                    }
                    Ok(row.iter().position(|&v| v == 1.).unwrap())
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            class_indices(y, batch, classes.max(2))?
        };
        let correct = predicted
            .iter()
            .zip(&expected)
            .filter(|(p, t)| p == t)
            .count();
        Ok(correct as f32 / batch.max(1) as f32)
    }

    pub fn save_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        Model::save_weights(self, path)
    }

    pub fn load_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        Model::load_weights(self, path)
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared training configuration for functional and user-defined models.
#[derive(Clone, Copy, Debug)]
pub struct FitOptions<'a> {
    pub epochs: usize,
    pub batch_size: usize,
    pub shuffle: bool,
    pub verbose: bool,
    /// Number of ready batches to queue ahead of training. Zero is synchronous.
    pub prefetch: usize,
    /// Optional TensorBoard event directory. Flush train/loss after each epoch.
    pub log_dir: Option<&'a Path>,
}

impl Default for FitOptions<'_> {
    fn default() -> Self {
        Self {
            epochs: 1,
            batch_size: 32,
            shuffle: true,
            verbose: false,
            prefetch: 0,
            log_dir: None,
        }
    }
}

/// A differentiable model with ordered inputs and outputs.
/// Return each shared trainable variable once, in stable checkpoint order.
pub trait Model: Send + Sync {
    fn forward(&self, inputs: &[TrackedTensor], training: bool) -> Result<Vec<TrackedTensor>>;
    fn trainable_variables(&self) -> Vec<Variable>;

    fn count_params(&self) -> usize {
        self.trainable_variables()
            .iter()
            .map(|v| v.shape().numel())
            .sum()
    }

    fn predict(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let xs: Vec<_> = inputs
            .iter()
            .cloned()
            .map(TrackedTensor::constant)
            .collect();
        Ok(self
            .forward(&xs, false)?
            .into_iter()
            .map(TrackedTensor::into_tensor)
            .collect())
    }

    /// Use the same loss on each output, summing the scalar losses before backprop.
    fn train_step(
        &self,
        inputs: &[Tensor],
        targets: &[Tensor],
        loss_fn: &dyn Loss,
        optimizer: &mut dyn Optimizer,
    ) -> Result<f32> {
        let vars = self.trainable_variables();
        let (value, grads) = {
            let tape = GradientTape::new();
            let xs: Vec<_> = inputs
                .iter()
                .cloned()
                .map(TrackedTensor::constant)
                .collect();
            let outputs = self.forward(&xs, true)?;
            if targets.len() != outputs.len() || targets.is_empty() {
                return Err(TfError::InvalidArgument(format!(
                    "expected {} target(s), got {}",
                    outputs.len(),
                    targets.len()
                )));
            }
            let mut loss = loss_fn.compute(&targets[0], &outputs[0])?;
            for (target, output) in targets[1..].iter().zip(&outputs[1..]) {
                loss = loss.add(&loss_fn.compute(target, output)?)?;
            }
            (loss.to_scalar()?, tape.gradients_for_vars(&loss, &vars)?)
        };
        let updates: Vec<_> = grads.into_iter().zip(vars).collect();
        optimizer.apply_gradients(&updates)?;
        Ok(value)
    }

    /// Shuffle all inputs and targets together, gathering only the current mini-batch.
    fn fit(
        &self,
        inputs: &[Tensor],
        targets: &[Tensor],
        loss_fn: &dyn Loss,
        optimizer: &mut dyn Optimizer,
        options: FitOptions<'_>,
    ) -> Result<History> {
        let n = inputs
            .first()
            .and_then(|x| x.dims().first())
            .copied()
            .unwrap_or(0);
        if n == 0
            || targets.is_empty()
            || options.batch_size == 0
            || inputs
                .iter()
                .chain(targets)
                .any(|x| x.dims().first() != Some(&n))
        {
            return Err(TfError::InvalidArgument(
                "fit requires nonempty inputs and targets of equal length and a positive batch size".into()
            ));
        }
        let mut writer = options.log_dir.map(SummaryWriter::new).transpose()?;
        let mut history = History::default();
        for epoch in 1..=options.epochs {
            let indices = epoch_indices(n, options.shuffle);
            let mut total = 0.0;
            for_batches(
                &indices,
                options.batch_size,
                options.prefetch,
                |chunk| {
                    let gather = |xs: &[Tensor]| -> Result<Vec<_>> {
                        xs.iter().map(|x| x.gather_rows(chunk)).collect()
                    };
                    Ok((gather(inputs)?, gather(targets)?, chunk.len()))
                },
                |(xs, ys, size)| {
                    total += self.train_step(&xs, &ys, loss_fn, optimizer)? * size as f32;
                    Ok(())
                },
            )?;
            let loss = total / n as f32;
            history.losses.push(loss);
            if let Some(writer) = &mut writer {
                writer.scalar("train/loss", loss, epoch as u64)?;
                writer.flush()?;
            }
            if options.verbose {
                println!("Epoch {epoch:>4}/{} - loss: {loss:.6}", options.epochs);
            }
        }
        Ok(history)
    }

    /// Save all trainable weights to a JSON checkpoint file.
    fn save_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut entries = Vec::new();
        for var in self.trainable_variables() {
            let data = var.value().to_tensor_data()?;
            if data.values.iter().any(|v| !v.is_finite()) {
                return Err(TfError::SerializationError(format!(
                    "non-finite weight in '{}'",
                    var.name()
                )));
            }
            entries.push((var.name().to_string(), data));
        }
        let ckpt = Checkpoint {
            format_version: 1,
            variables: entries,
        };
        let json = serde_json::to_string_pretty(&ckpt)
            .map_err(|e| TfError::SerializationError(e.to_string()))?;
        replace_checkpoint(path.as_ref(), json.as_bytes())
            .map_err(|e| TfError::SerializationError(e.to_string()))?;
        Ok(())
    }

    /// Load trainable weights from a JSON checkpoint file.
    fn load_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        let json =
            fs::read_to_string(path).map_err(|e| TfError::SerializationError(e.to_string()))?;
        let ckpt: Checkpoint =
            serde_json::from_str(&json).map_err(|e| TfError::SerializationError(e.to_string()))?;
        if ckpt.format_version != 1 {
            return Err(TfError::SerializationError(format!(
                "unsupported checkpoint format {}",
                ckpt.format_version
            )));
        }
        let vars = self.trainable_variables();
        if vars.len() != ckpt.variables.len() {
            return Err(TfError::SerializationError(format!(
                "checkpoint variable count mismatch: model has {}, checkpoint has {}",
                vars.len(),
                ckpt.variables.len()
            )));
        }
        // Validate the whole file before mutating any shared layer.
        let mut values = Vec::with_capacity(vars.len());
        for (var, (ckpt_name, td)) in vars.iter().zip(ckpt.variables.iter()) {
            if ckpt_name != var.name() && !(generated_name(ckpt_name) && generated_name(var.name()))
            {
                return Err(TfError::SerializationError(format!(
                    "name mismatch: expected '{}', found '{}'",
                    var.name(),
                    ckpt_name
                )));
            }
            // Compare dimensions before calculating any product from file data.
            if td.shape != var.shape().dims() {
                return Err(TfError::SerializationError(format!(
                    "shape mismatch for '{}': model {:?} vs checkpoint {:?}",
                    ckpt_name,
                    var.shape().dims(),
                    td.shape
                )));
            }
            let tensor = Tensor::from_tensor_data(td)?;
            if tensor.dtype() != var.value().dtype() {
                return Err(TfError::DTypeMismatch {
                    expected: var.value().dtype(),
                    actual: tensor.dtype(),
                });
            }
            values.push(tensor);
        }
        for (var, tensor) in vars.iter().zip(values) {
            var.assign(tensor);
        }
        Ok(())
    }
}

impl Model for Sequential {
    fn forward(&self, inputs: &[TrackedTensor], training: bool) -> Result<Vec<TrackedTensor>> {
        let [x] = inputs else {
            return Err(TfError::InvalidArgument(
                "Sequential expects one input".into(),
            ));
        };
        Ok(vec![self.forward(x, training)?])
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        self.trainable_variables()
    }
}
