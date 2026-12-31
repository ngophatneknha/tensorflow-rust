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

    /// Visit one epoch in order. A positive buffer size enables bounded prefetch.
    /// Returning an error stops the worker, including when the queue is full.
    pub fn for_each_batch(
        &self,
        prefetch: usize,
        mut visit: impl FnMut(&Tensor, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let indices = epoch_indices(self.len(), self.shuffle);
        for_batches(
            &indices,
            self.batch_size,
            prefetch,
            |rows| Ok((self.x.gather_rows(rows)?, self.y.gather_rows(rows)?)),
            |(x, y)| visit(&x, &y),
        )
    }

    /// Collect a complete epoch. Use for_each_batch to bound memory usage.
    pub fn batches(&self) -> Result<Vec<(Tensor, Tensor)>> {
        let mut out = Vec::new();
        self.for_each_batch(0, |x, y| {
            out.push((x.clone(), y.clone()));
            Ok(())
        })?;
        Ok(out)
    }
}

pub(crate) fn epoch_indices(n: usize, shuffle: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..n).collect();
    if shuffle {
        with_global_rng(|rng| rng.shuffle(&mut indices));
    }
    indices
}

/// Only materialization runs on the producer. The tape and optimizer stay on
/// the caller thread. Scoped threads cannot outlive the borrowed dataset.
pub(crate) fn for_batches<T: Send>(
    indices: &[usize],
    batch_size: usize,
    prefetch: usize,
    prepare: impl Fn(&[usize]) -> Result<T> + Send,
    mut visit: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    if batch_size == 0 {
        return Err(TfError::InvalidArgument(
            "batch size must be positive".into(),
        ));
    }
    let chunks = indices.chunks(batch_size);
    if prefetch == 0 || chunks.len() <= 1 {
        for rows in chunks {
            visit(prepare(rows)?)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(prefetch.min(chunks.len()));
        let worker = std::thread::Builder::new()
            .name("tf-prefetch".into())
            .spawn_scoped(scope, move || {
                for rows in chunks {
                    let item = prepare(rows);
                    let failed = item.is_err();
                    if tx.send(item).is_err() || failed {
                        break;
                    }
                }
            })
            .map_err(|e| TfError::InvalidArgument(format!("cannot start prefetch: {e}")))?;
        // Consuming the receiver drops it before join, even on a visitor error.
        let result = rx.into_iter().try_for_each(|item| visit(item?));
        worker
            .join()
            .map_err(|_| TfError::InvalidArgument("prefetch thread panicked".into()))?;
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_preserves_order_dtype_and_tail() -> Result<()> {
        let xs = Tensor::from_vec_i64(vec![5, 6, 7, 8, 9], [5])?;
        let ys = Tensor::from_1d(&[10., 12., 14., 16., 18.]);
        let data = Dataset::from_tensor_slices(xs, ys)?.batch(2);
        for buffer in [0, 1, 10] {
            let mut rows = Vec::new();
            data.for_each_batch(buffer, |x, y| {
                assert_eq!(x.dtype(), tf_core::DType::I64);
                let ids = x.to_vec_i64()?;
                assert_eq!(
                    y.to_vec()?,
                    ids.iter().map(|&i| 2. * i as f32).collect::<Vec<_>>()
                );
                rows.push(ids);
                Ok(())
            })?;
            assert_eq!(rows, [vec![5, 6], vec![7, 8], vec![9]]);
        }
        Ok(())
    }

    #[test]
    fn prefetch_stops_on_either_error() {
        let expected = TfError::InvalidArgument("stop".into());
        let indices: Vec<_> = (0..100).collect();
        let err = for_batches(&indices, 1, 1, |_| Ok(()), |_| Err(expected.clone()));
        assert_eq!(err, Err(expected.clone()));
        let mut seen = Vec::new();
        let err = for_batches(
            &indices,
            1,
            1,
            |row| {
                if row[0] == 2 {
                    Err(expected.clone())
                } else {
                    Ok(row[0])
                }
            },
            |item| {
                seen.push(item);
                Ok(())
            },
        );
        assert_eq!(err, Err(expected));
        assert_eq!(seen, [0, 1]);
    }
}
