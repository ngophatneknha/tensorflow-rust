use tf_autograd::TrackedTensor;
use tf_core::{Result, Tensor, TfError};

/// Loss function trait (mirrors `tf.keras.losses.Loss`).
pub trait Loss: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor>;
}

/// Allow one label per sample in either vector or column form. Any other
/// shape mismatch would let broadcasting mix samples or output channels.
fn aligned_targets(labels: &Tensor, predictions: &TrackedTensor) -> Result<TrackedTensor> {
    let aligned = match (labels.dims(), predictions.dims()) {
        (a, b) if a == b => labels.clone(),
        ([n], [m, 1]) if n == m => labels.expand_dims(-1)?,
        ([n, 1], [m]) if n == m => labels.reshape(&[*n as isize])?,
        _ => {
            return Err(TfError::ShapeMismatch {
                expected: predictions.dims().to_vec(),
                actual: labels.dims().to_vec(),
            })
        }
    };
    Ok(TrackedTensor::constant(aligned.cast(predictions.dtype())))
}

pub(crate) fn class_indices(labels: &Tensor, batch: usize, classes: usize) -> Result<Vec<usize>> {
    if labels.dims() != [batch] && labels.dims() != [batch, 1] {
        return Err(TfError::ShapeMismatch {
            expected: vec![batch],
            actual: labels.dims().to_vec(),
        });
    }
    labels
        .to_vec_f64()?
        .into_iter()
        .enumerate()
        .map(|(row, label)| {
            if !label.is_finite() || label.fract() != 0.0 || label < 0.0 || label >= classes as f64
            {
                return Err(TfError::InvalidArgument(format!(
                    "invalid class label {label} at row {row}, expected an integer in 0..{classes}"
                )));
            }
            Ok(label as usize)
        })
        .collect()
}

/// Mean Squared Error: `mean((y_pred - y_true)^2)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MeanSquaredError;

impl Loss for MeanSquaredError {
    fn name(&self) -> &'static str {
        "mse"
    }

    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor> {
        let target = aligned_targets(y_true, y_pred)?;
        y_pred.sub(&target)?.square()?.mean()
    }
}

/// Binary Cross-Entropy loss (`tf.keras.losses.BinaryCrossentropy`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BinaryCrossentropy {
    pub from_logits: bool,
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
        let y = aligned_targets(y_true, y_pred)?;
        let one = TrackedTensor::constant(Tensor::scalar(1.0));
        if self.from_logits {
            // Both branches stay finite for finite logits. Computing softplus(-x)
            // directly also avoids cancellation in the loss for confident positives.
            let positive = y.mul(&y_pred.neg()?.softplus()?)?;
            let negative = one.sub(&y)?.mul(&y_pred.softplus()?)?;
            return positive.add(&negative)?.mean();
        }
        let eps = 1e-7f32;
        let p = y_pred.clamp(eps, 1.0 - eps)?;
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
        if y_true.shape() != y_pred.shape() {
            return Err(TfError::ShapeMismatch {
                expected: y_pred.dims().to_vec(),
                actual: y_true.dims().to_vec(),
            });
        }
        let y = TrackedTensor::constant(y_true.cast(y_pred.dtype()));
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
        let labels = class_indices(y_true, batch, num_classes)?;
        let mut one_hot = vec![0.0f32; batch * num_classes];
        for (i, cls) in labels.into_iter().enumerate() {
            one_hot[i * num_classes + cls] = 1.0;
        }
        let y_oh = Tensor::from_vec(one_hot, [batch, num_classes])?;
        CategoricalCrossentropy::new(self.from_logits).compute(&y_oh, y_pred)
    }
}

/// Mean next-token cross entropy for `[B,T,V]` logits and `[B,T]` i64 labels.
/// Right-padding positions do not contribute to either the sum or divisor.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenCrossEntropy {
    pub ignore_id: Option<usize>,
}
impl TokenCrossEntropy {
    pub(crate) fn sum_and_count(
        &self,
        labels: &Tensor,
        logits: &TrackedTensor,
    ) -> Result<(TrackedTensor, usize)> {
        use crate::sequence::invalid;
        let &[b, t, v] = logits.dims() else {
            return Err(invalid("expected logits [batch,time,vocab]"));
        };
        if labels.dims() != [b, t] || logits.dtype() != tf_core::DType::F32 {
            return Err(invalid("expected aligned token labels and f32 scores"));
        }
        let mut coeff = vec![0.; logits.numel()];
        let mut count = 0;
        for (i, id) in crate::embedding::indices(labels, v)?
            .into_iter()
            .enumerate()
        {
            if Some(id) != self.ignore_id {
                coeff[i * v + id] = -1.;
                count += 1;
            }
        }
        if count == 0 {
            return Err(invalid("no active targets"));
        }
        let mask = Tensor::from_vec(coeff, [b, t, v])?;
        Ok((logits.log_softmax(-1)?.mul(&mask.into())?.sum()?, count))
    }
}
impl Loss for TokenCrossEntropy {
    fn name(&self) -> &'static str {
        "token_cross_entropy"
    }
    fn compute(&self, y_true: &Tensor, y_pred: &TrackedTensor) -> Result<TrackedTensor> {
        let (sum, count) = self.sum_and_count(y_true, y_pred)?;
        sum.div_scalar(count as f32)
    }
}
