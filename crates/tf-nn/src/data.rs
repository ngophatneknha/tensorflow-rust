use tf_core::rng::with_global_rng;
use tf_core::{Result, Tensor, TfError};

/// Simple mini-batch dataset (inspired by `tf.data.Dataset.from_tensor_slices`).
#[derive(Debug, Clone)]
pub struct Dataset {
    pub x: Tensor,
    pub y: Tensor,
    pub batch_size: usize,
    pub shuffle: bool,
}

impl Dataset {
    pub fn from_tensor_slices(x: Tensor, y: Tensor) -> Result<Self> {
        if x.rank() == 0 || y.rank() == 0 || x.dims()[0] != y.dims()[0] {
            return Err(TfError::ShapeMismatch {
                expected: x.dims().to_vec(),
                actual: y.dims().to_vec(),
            });
        }
        Ok(Self {
            x,
            y,
            batch_size: 32,
            shuffle: false,
        })
    }

    pub fn batch(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    pub fn len(&self) -> usize {
        self.x.dims()[0]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Generate mini-batches `(x_batch, y_batch)` for one epoch.
    pub fn batches(&self) -> Result<Vec<(Tensor, Tensor)>> {
        let n = self.len();
        let mut indices: Vec<usize> = (0..n).collect();
        if self.shuffle {
            with_global_rng(|rng| rng.shuffle(&mut indices));
        }
        let mut out = Vec::with_capacity(n.div_ceil(self.batch_size));
        for chunk in indices.chunks(self.batch_size) {
            let xb = self.x.gather_rows(chunk)?;
            let yb = self.y.gather_rows(chunk)?;
            out.push((xb, yb));
        }
        Ok(out)
    }
}
