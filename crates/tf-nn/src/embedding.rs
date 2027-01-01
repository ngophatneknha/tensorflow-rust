use crate::{sequence::*, Initializer, Layer};
use std::sync::Arc;
use tf_autograd::{TrackedTensor as T, Variable};
use tf_core::{DType, Result, Tensor};

#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Variable,
    vocab: usize,
    width: usize,
}

pub(crate) fn indices(ids: &Tensor, vocab: usize) -> Result<Vec<usize>> {
    if ids.dtype() != DType::I64 || ids.dims().contains(&0) {
        return Err(invalid("expected nonempty i64 token IDs"));
    }
    ids.to_vec_i64()?
        .into_iter()
        .map(|id| {
            usize::try_from(id)
                .ok()
                .filter(|&i| i < vocab)
                .ok_or_else(|| invalid("token ID out of range"))
        })
        .collect()
}

// The adjoint of row selection is scatter-add. Record both operations so
// higher-order differentiation also works with repeated token IDs.
fn gather(w: &T, rows: Arc<[usize]>) -> Result<T> {
    let (v, d) = (w.dims()[0], w.dims()[1]);
    matrix(rows.len(), d)?;
    let value = w.tensor().gather_rows(&rows)?;
    Ok(T::custom_gradient(
        &[w],
        value,
        Arc::new(move |dy| {
            let mut grad = vec![0.; v * d];
            for (&id, row) in rows.iter().zip(dy.to_vec()?.chunks_exact(d)) {
                for (dst, g) in grad[id * d..(id + 1) * d].iter_mut().zip(row) {
                    *dst += g;
                }
            }
            let ids = rows.clone();
            Ok(vec![T::custom_gradient(
                &[dy],
                Tensor::from_vec(grad, [v, d])?,
                Arc::new(move |dd| Ok(vec![gather(dd, ids.clone())?])),
            )])
        }),
    ))
}

impl Embedding {
    pub fn new(vocab: usize, width: usize) -> Result<Self> {
        matrix(vocab, width)?;
        let w = Initializer::GlorotUniform.init([vocab, width], vocab, width);
        Ok(Self {
            weight: Variable::named(w, "embedding/table", true),
            vocab,
            width,
        })
    }
    /// Project hidden states back to vocabulary logits with the same table.
    pub fn project(&self, hidden: &T) -> Result<T> {
        hidden.matmul(&self.weight.read().transpose_axes(0, 1)?)
    }
}

impl Layer for Embedding {
    fn name(&self) -> &str {
        "embedding"
    }
    fn layer_type(&self) -> &'static str {
        "Embedding"
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        vec![self.weight.clone()]
    }
    fn call(&self, input: &T, _training: bool) -> Result<T> {
        let ids = indices(input.tensor(), self.vocab)?;
        let w = self.weight.read();
        if w.dims() != [self.vocab, self.width] || w.dtype() != DType::F32 {
            return Err(invalid("invalid embedding table"));
        }
        let mut shape: Vec<_> = input.dims().iter().map(|&n| n as isize).collect();
        shape.push(self.width as isize);
        gather(&w, ids.into())?.reshape(&shape)
    }
}
