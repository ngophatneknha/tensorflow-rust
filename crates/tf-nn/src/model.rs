use crate::data::Dataset;
use crate::layers::Layer;
use crate::losses::Loss;
use crate::optimizers::Optimizer;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use tf_autograd::{GradientTape, TrackedTensor, Variable};
use tf_core::{Result, Tensor, TensorData, TfError};

/// Training history returned by `Sequential::fit`.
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
        self.layers
            .iter()
            .flat_map(|l| l.trainable_variables())
            .collect()
    }

    /// Total number of trainable scalar parameters.
    pub fn count_params(&self) -> usize {
        self.layers.iter().map(|l| l.param_count()).sum()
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
        out.push_str(&format!("Total trainable params: {}\n", self.count_params()));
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
        let vars = self.trainable_variables();
        let (loss_val, grads) = {
            let tape = GradientTape::new();
            let x = TrackedTensor::constant(x_batch.clone());
            let preds = self.forward(&x, true)?;
            let loss = loss_fn.compute(y_batch, &preds)?;
            let loss_scalar = loss.to_scalar()?;
            let grads = tape.gradients_for_vars(&loss, &vars)?;
            (loss_scalar, grads)
        };
        let grads_and_vars: Vec<(Option<Tensor>, Variable)> =
            grads.into_iter().zip(vars).collect();
        optimizer.apply_gradients(&grads_and_vars)?;
        Ok(loss_val)
    }

    /// High-level training loop (mirrors `model.fit(...)`).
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
        let dataset = Dataset::from_tensor_slices(x.clone(), y.clone())?
            .batch(batch_size)
            .shuffle(shuffle);
        let mut history = History::default();

        for epoch in 0..epochs {
            let batches = dataset.batches()?;
            let mut epoch_loss = 0.0f32;
            let num_batches = batches.len().max(1);
            for (xb, yb) in &batches {
                epoch_loss += self.train_step(xb, yb, loss_fn, optimizer)?;
            }
            epoch_loss /= num_batches as f32;
            history.losses.push(epoch_loss);
            if verbose {
                println!(
                    "Epoch {:>4}/{} - loss: {:.6}",
                    epoch + 1,
                    epochs,
                    epoch_loss
                );
            }
        }
        Ok(history)
    }

    /// Evaluate loss on a dataset.
    pub fn evaluate_loss(&self, x: &Tensor, y: &Tensor, loss_fn: &dyn Loss) -> Result<f32> {
        let preds = self.forward(&TrackedTensor::constant(x.clone()), false)?;
        loss_fn.compute(y, &preds)?.to_scalar()
    }

    /// Compute classification accuracy for multi-class logits/probabilities `[N, C]`
    /// against either one-hot `[N, C]` or sparse integer labels `[N]`.
    pub fn evaluate_accuracy(&self, x: &Tensor, y: &Tensor) -> Result<f32> {
        let preds = self.predict(x)?;
        let (pred_cls, _) = preds.argmax(-1)?;
        let n = pred_cls.len();
        if n == 0 {
            return Ok(0.0);
        }
        let correct = if y.rank() == 2 && y.dims()[1] > 1 {
            let (true_cls, _) = y.argmax(-1)?;
            pred_cls
                .iter()
                .zip(true_cls.iter())
                .filter(|(p, t)| p == t)
                .count()
        } else {
            let true_vals = y.to_vec()?;
            pred_cls
                .iter()
                .zip(true_vals.iter())
                .filter(|(&p, &t)| p == (t.round() as usize))
                .count()
        };
        Ok(correct as f32 / n as f32)
    }

    /// Save all trainable weights to a JSON checkpoint file.
    pub fn save_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut entries = Vec::new();
        for var in self.trainable_variables() {
            entries.push((var.name().to_string(), var.value().to_tensor_data()?));
        }
        let ckpt = Checkpoint {
            format_version: 1,
            variables: entries,
        };
        let json = serde_json::to_string_pretty(&ckpt)
            .map_err(|e| TfError::SerializationError(e.to_string()))?;
        fs::write(path, json).map_err(|e| TfError::SerializationError(e.to_string()))?;
        Ok(())
    }

    /// Load trainable weights from a JSON checkpoint file.
    pub fn load_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        let json =
            fs::read_to_string(path).map_err(|e| TfError::SerializationError(e.to_string()))?;
        let ckpt: Checkpoint = serde_json::from_str(&json)
            .map_err(|e| TfError::SerializationError(e.to_string()))?;
        let vars = self.trainable_variables();
        if vars.len() != ckpt.variables.len() {
            return Err(TfError::SerializationError(format!(
                "checkpoint variable count mismatch: model has {}, checkpoint has {}",
                vars.len(),
                ckpt.variables.len()
            )));
        }
        for (var, (ckpt_name, td)) in vars.iter().zip(ckpt.variables.iter()) {
            let tensor = Tensor::from_tensor_data(td)?;
            if tensor.shape() != &var.shape() {
                return Err(TfError::SerializationError(format!(
                    "shape mismatch for '{}': model {:?} vs checkpoint {:?}",
                    ckpt_name,
                    var.shape().dims(),
                    tensor.dims()
                )));
            }
            var.assign(tensor);
        }
        Ok(())
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}
