//! Scaled dot-product attention with independent projections and visible-token masks.
use crate::{sequence::*, Activation, Dense, Dropout, Initializer, Layer};
use tf_autograd::{TrackedTensor as T, Variable};
use tf_core::{DType, Result, Tensor};

#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    width: usize,
    heads: usize,
    causal: bool,
    dropout: Dropout,
    query: Dense,
    key: Dense,
    value: Dense,
    output: Dense,
}
impl MultiHeadAttention {
    pub fn new(width: usize, heads: usize) -> Result<Self> {
        Self::named(width, heads, 0., "attention")
    }
    pub(crate) fn named(width: usize, heads: usize, rate: f32, name: &str) -> Result<Self> {
        matrix(width, width)?;
        if heads == 0 || !width.is_multiple_of(heads) || !(0.0..1.).contains(&rate) {
            return Err(invalid(
                "heads must divide width and dropout must be in [0,1)",
            ));
        }
        let dense = |part| {
            Dense::with_options(
                width,
                width,
                Activation::Linear,
                true,
                Initializer::GlorotUniform,
                format!("{name}_{heads}/{part}"),
            )
        };
        Ok(Self {
            width,
            heads,
            causal: false,
            dropout: Dropout::new(rate),
            query: dense("query"),
            key: dense("key"),
            value: dense("value"),
            output: dense("output"),
        })
    }
    pub fn causal(mut self, enabled: bool) -> Self {
        self.causal = enabled;
        self
    }
    pub fn with_dropout(mut self, rate: f32) -> Result<Self> {
        if !(0.0..1.).contains(&rate) {
            return Err(invalid("expected dropout in [0,1)"));
        }
        self.dropout = Dropout::new(rate);
        Ok(self)
    }
    fn split(&self, x: &T) -> Result<T> {
        let [b, t, d] = [x.dims()[0], x.dims()[1], self.width / self.heads];
        x.reshape(&[b as isize, t as isize, self.heads as isize, d as isize])?
            .permute(&[0, 2, 1, 3])
    }
    /// Query, key, value use `[B,Q,D]`, `[B,K,D]`, `[B,K,D]`. The optional
    /// bool mask `[B,Q,K]` is shared across heads. True means visible.
    /// Returns projected output and pre-dropout weights `[B,H,Q,K]`.
    /// A fully masked query yields zero weights and zero output even with bias.
    pub fn attend(
        &self,
        query: &T,
        key: &T,
        value: &T,
        mask: Option<&Tensor>,
        training: bool,
    ) -> Result<(T, T)> {
        let (b, q) = sequence(query, self.width)?;
        let (bk, k) = sequence(key, self.width)?;
        if b != bk || sequence(value, self.width)? != (b, k) || (self.causal && q != k) {
            return Err(invalid("incompatible attention batches or lengths"));
        }
        if mask.is_some_and(|m| m.dtype() != DType::Bool || m.dims() != [b, q, k]) {
            return Err(invalid(
                "expected boolean attention mask [batch, queries, keys]",
            ));
        }
        matrix(b * q, self.heads.saturating_mul(k))?;
        let queries = self.split(&self.query.call(query, training)?)?;
        let keys = self.split(&self.key.call(key, training)?)?;
        let values = self.split(&self.value.call(value, training)?)?;
        let scores = queries
            .matmul(&keys.transpose_axes(-1, -2)?)?
            .div_scalar(((self.width / self.heads) as f32).sqrt())?;
        let (weights, valid) = if mask.is_some() || self.causal {
            let mut keep = if let Some(m) = mask {
                m.to_vec_bool()?
            } else {
                vec![true; b * q * k]
            };
            let mut valid = Vec::with_capacity(b * q);
            for (i, row) in keep.chunks_exact_mut(k).enumerate() {
                if self.causal {
                    row[i % q + 1..].fill(false);
                }
                valid.push(row.contains(&true));
            }
            // Avoid softmax(-inf,...,-inf) by filling empty rows with zeros.
            let fill = Tensor::from_vec(
                valid
                    .iter()
                    .map(|&ok| if ok { f32::NEG_INFINITY } else { 0. })
                    .collect(),
                [b, 1, q, 1],
            )?;
            let keep = Tensor::from_vec_bool(keep, [b, 1, q, k])?;
            let masked = T::where_cond(&keep, &scores, &fill.into())?;
            let probs = masked.softmax(-1)?.apply_mask(keep.cast(DType::F32))?;
            (
                probs,
                Some(Tensor::from_vec_bool(valid, [b, q, 1])?.cast(DType::F32)),
            )
        } else {
            (scores.softmax(-1)?, None)
        };
        let merged = self
            .dropout
            .call(&weights, training)?
            .matmul(&values)?
            .permute(&[0, 2, 1, 3])?
            .reshape(&[b as isize, q as isize, self.width as isize])?;
        let out = self.output.call(&merged, training)?;
        let out = if let Some(valid) = valid {
            out.apply_mask(valid)?
        } else {
            out
        };
        Ok((out, weights))
    }
}
impl Layer for MultiHeadAttention {
    fn name(&self) -> &str {
        "multi_head_attention"
    }
    fn layer_type(&self) -> &'static str {
        "MultiHeadAttention"
    }
    fn call(&self, x: &T, training: bool) -> Result<T> {
        Ok(self.attend(x, x, x, None, training)?.0)
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        [&self.query, &self.key, &self.value, &self.output]
            .into_iter()
            .flat_map(Layer::trainable_variables)
            .collect()
    }
}
