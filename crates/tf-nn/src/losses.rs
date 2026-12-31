use tf_autograd::TrackedTensor;
use tf_core::{Result, Tensor, TfError};

/// Loss function trait (mirrors `tf.keras.losses.Loss`).
pub trait Loss: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor>;
}

/// Mean Squared Error: `mean((y_pred - y_true)^2)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MeanSquaredError;

impl Loss for MeanSquaredError {
    fn name(&self) -> &'static str {
        "mse"
    }

    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor> {
        let target = TrackedTensor::constant(y_true.clone());
        y_pred.sub(&target)?.square()?.mean()
    }
}

/// Binary Cross-Entropy loss (`tf.keras.losses.BinaryCrossentropy`).
#[derive(Debug, Clone, Copy)]
pub struct BinaryCrossentropy {
    pub from_logits: bool,
}

impl Default for BinaryCrossentropy {
    fn default() -> Self {
        Self { from_logits: false }
    }
}

impl BinaryCrossentropy {
    pub fn new(from_logits: bool) -> Self {
        Self { from_logits }
    }
}

impl Loss for BinaryCrossentropy {
    fn name(&self) -> &'static str {
        "binary_crossentropy"
    }

    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor> {
        let probs = if self.from_logits {
            y_pred.sigmoid()?
        } else {
            y_pred.clone()
        };
        let eps = 1e-7f32;
        let p = probs.clamp(eps, 1.0 - eps)?;
        let y = TrackedTensor::constant(y_true.clone());
        let one = TrackedTensor::constant(Tensor::scalar(1.0));
        let term1 = y.mul(&p.log()?)?;
        let term2 = one.sub(&y)?.mul(&one.sub(&p)?.log()?)?;
        term1.add(&term2)?.neg()?.mean()
    }
}

/// Categorical Cross-Entropy for one-hot encoded targets (`tf.keras.losses.CategoricalCrossentropy`).
#[derive(Debug, Clone, Copy)]
pub struct CategoricalCrossentropy {
    pub from_logits: bool,
}

impl Default for CategoricalCrossentropy {
    fn default() -> Self {
        Self { from_logits: true }
    }
}

impl CategoricalCrossentropy {
    pub fn new(from_logits: bool) -> Self {
        Self { from_logits }
    }
}

impl Loss for CategoricalCrossentropy {
    fn name(&self) -> &'static str {
        "categorical_crossentropy"
    }

    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor> {
        let y = TrackedTensor::constant(y_true.clone());
        let log_probs = if self.from_logits {
            y_pred.log_softmax(-1)?
        } else {
            y_pred.clamp(1e-7, 1.0)?.log()?
        };
        let per_sample = y.mul(&log_probs)?.sum_axes(&[-1], false)?.neg()?;
        per_sample.mean()
    }
}

/// Sparse Categorical Cross-Entropy for integer class indices `[N]` (`tf.keras.losses.SparseCategoricalCrossentropy`).
#[derive(Debug, Clone, Copy)]
pub struct SparseCategoricalCrossentropy {
    pub from_logits: bool,
}

impl Default for SparseCategoricalCrossentropy {
    fn default() -> Self {
        Self { from_logits: true }
    }
}

impl SparseCategoricalCrossentropy {
    pub fn new(from_logits: bool) -> Self {
        Self { from_logits }
    }
}

impl Loss for SparseCategoricalCrossentropy {
    fn name(&self) -> &'static str {
        "sparse_categorical_crossentropy"
    }

    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor> {
        let dims = y_pred.dims();
        if dims.len() != 2 {
            return Err(TfError::InvalidShape {
                shape: dims.to_vec(),
                reason: "SparseCategoricalCrossentropy expects 2D [batch, num_classes] predictions"
                    .into(),
            });
        }
        let batch = dims[0];
        let num_classes = dims[1];
        let labels = y_true.to_vec()?;
        if labels.len() != batch {
            return Err(TfError::ShapeMismatch {
                expected: vec![batch],
                actual: vec![labels.len()],
            });
        }
        let mut one_hot = vec![0.0f32; batch * num_classes];
        for (i, &lbl) in labels.iter().enumerate() {
            let cls = lbl as usize;
            if cls >= num_classes {
                return Err(TfError::IndexOutOfBounds {
                    index: cls,
                    dim: num_classes,
                });
            }
            one_hot[i * num_classes + cls] = 1.0;
        }
        let y_oh = Tensor::from_vec(one_hot, [batch, num_classes])?;
        CategoricalCrossentropy::new(self.from_logits).compute(&y_oh, y_pred)
    }
}
