//! First-order reverse-mode differentiation over immutable WGPU buffers.
use std::collections::HashMap;
use tf_core::{GpuTensor as T, Result, TfError};

enum Op {
    Add(T, T),
    Sub(T, T),
    Mul(T, T),
    Scale(T, f32),
    Relu(T),
    Bias(T, T),
    Mean(T),
    Reshape(T),
    Linear {
        input: T,
        weight: T,
        bias: Option<T>,
        relu: bool,
    },
    Attention {
        q: T,
        k: T,
        v: T,
        causal: bool,
    },
}

/// A single-use, explicit recording of GPU operations. Cloned tensors keep
/// their identity. Calls on a bare GpuTensor deliberately bypass recording.
#[derive(Default)]
pub struct GpuTape {
    ops: Vec<(T, Op)>,
}

#[derive(Default)]
pub struct GpuGradients(HashMap<u64, T>);
impl GpuGradients {
    pub fn get(&self, x: &T) -> Option<&T> {
        self.0.get(&x.id())
    }
    fn add(&mut self, x: &T, grad: T) -> Result<()> {
        let value = match self.get(x) {
            Some(prev) => prev.add(&grad)?,
            None => grad,
        };
        self.0.insert(x.id(), value);
        Ok(())
    }
}
impl GpuTape {
    pub fn new() -> Self {
        Self::default()
    }
    fn record(&mut self, y: T, op: Op) -> T {
        self.ops.push((y.clone(), op));
        y
    }
    pub fn add(&mut self, x: &T, y: &T) -> Result<T> {
        Ok(self.record(x.add(y)?, Op::Add(x.clone(), y.clone())))
    }
    pub fn sub(&mut self, x: &T, y: &T) -> Result<T> {
        Ok(self.record(x.sub(y)?, Op::Sub(x.clone(), y.clone())))
    }
    pub fn mul(&mut self, x: &T, y: &T) -> Result<T> {
        Ok(self.record(x.mul(y)?, Op::Mul(x.clone(), y.clone())))
    }
    pub fn scale(&mut self, x: &T, scale: f32) -> Result<T> {
        Ok(self.record(x.scale(scale)?, Op::Scale(x.clone(), scale)))
    }
    pub fn relu(&mut self, x: &T) -> Result<T> {
        Ok(self.record(x.relu()?, Op::Relu(x.clone())))
    }
    pub fn add_bias(&mut self, x: &T, bias: &T) -> Result<T> {
        Ok(self.record(x.add_bias(bias)?, Op::Bias(x.clone(), bias.clone())))
    }
    pub fn reshape(&mut self, x: &T, shape: impl Into<tf_core::Shape>) -> Result<T> {
        Ok(self.record(x.reshape(shape)?, Op::Reshape(x.clone())))
    }
    pub fn mean(&mut self, x: &T) -> Result<T> {
        Ok(self.record(x.mean()?, Op::Mean(x.clone())))
    }
    pub fn mse(&mut self, x: &T, target: &T) -> Result<T> {
        let diff = self.sub(x, target)?;
        let square = self.mul(&diff, &diff)?;
        self.mean(&square)
    }
    pub fn matmul(&mut self, x: &T, w: &T) -> Result<T> {
        Ok(self.record(
            x.matmul(w)?,
            Op::Linear {
                input: x.clone(),
                weight: w.clone(),
                bias: None,
                relu: false,
            },
        ))
    }
    pub fn dense(&mut self, x: &T, w: &T, bias: &T, relu: bool) -> Result<T> {
        Ok(self.record(
            x.dense(w, bias, relu)?,
            Op::Linear {
                input: x.clone(),
                weight: w.clone(),
                bias: Some(bias.clone()),
                relu,
            },
        ))
    }
    pub fn flash_attention(&mut self, q: &T, k: &T, v: &T, causal: bool) -> Result<T> {
        Ok(self.record(
            q.flash_attention(k, v, causal)?,
            Op::Attention {
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                causal,
            },
        ))
    }
    /// Differentiate a scalar output. Use backward_with for a non-scalar VJP.
    pub fn backward(self, loss: &T) -> Result<GpuGradients> {
        if loss.numel() != 1 {
            return Err(TfError::AutogradError("expected scalar GPU loss".into()));
        }
        self.backward_with(loss, &loss.ones_like()?)
    }
    pub fn backward_with(self, target: &T, seed: &T) -> Result<GpuGradients> {
        if target.dims() != seed.dims() || !target.same_session(seed) {
            return Err(TfError::AutogradError("incompatible GPU seed".into()));
        }
        let mut grads = GpuGradients::default();
        grads.add(target, seed.clone())?;
        for (out, op) in self.ops.into_iter().rev() {
            let Some(dy) = grads.get(&out).cloned() else {
                continue;
            };
            match op {
                Op::Add(x, y) => {
                    grads.add(&x, dy.clone())?;
                    grads.add(&y, dy)?;
                }
                Op::Sub(x, y) => {
                    grads.add(&x, dy.clone())?;
                    grads.add(&y, dy.scale(-1.)?)?;
                }
                Op::Mul(x, y) => {
                    grads.add(&x, dy.mul(&y)?)?;
                    grads.add(&y, dy.mul(&x)?)?;
                }
                Op::Scale(x, s) => grads.add(&x, dy.scale(s)?)?,
                Op::Relu(x) => grads.add(&x, dy.relu_backward(&out)?)?,
                Op::Reshape(x) => grads.add(&x, dy.reshape(x.dims().to_vec())?)?,
                Op::Mean(x) => grads.add(&x, x.mean_backward(&dy)?)?,
                Op::Bias(x, b) => {
                    grads.add(&b, dy.sum_rows()?)?;
                    grads.add(&x, dy)?;
                }
                Op::Linear {
                    input,
                    weight,
                    bias,
                    relu,
                } => {
                    let g = if relu { dy.relu_backward(&out)? } else { dy };
                    grads.add(&input, g.matmul_transposed(&weight, false, true)?)?;
                    grads.add(&weight, input.matmul_transposed(&g, true, false)?)?;
                    if let Some(b) = bias {
                        grads.add(&b, g.sum_rows()?)?;
                    }
                }
                Op::Attention { q, k, v, causal } => {
                    let [dq, dk, dv] = q.flash_backward(&k, &v, &out, &dy, causal)?;
                    grads.add(&q, dq)?;
                    grads.add(&k, dk)?;
                    grads.add(&v, dv)?;
                }
            }
        }
        Ok(grads)
    }
}
