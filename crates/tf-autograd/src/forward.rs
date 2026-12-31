use tf_core::{Result, Tensor};

/// Dual-number tensor `(primal, tangent)` for **Forward-Mode Automatic Differentiation**
/// (Jacobian-Vector Product / JVP), mirroring `tf.autodiff.ForwardAccumulator`.
///
/// Computes `(f(x), J_f(x) · v)` in a single forward pass with O(1) memory overhead —
/// ideal when the number of inputs is much smaller than the number of outputs, or for
/// directional derivatives and fast Hessian-Vector Products (forward-over-reverse).
#[derive(Debug, Clone)]
pub struct DualTensor {
    pub primal: Tensor,
    pub tangent: Tensor,
}

impl DualTensor {
    /// Create a dual tensor from primal value `x` and directional tangent `dx`.
    pub fn new(primal: Tensor, tangent: Tensor) -> Result<Self> {
        if primal.shape() != tangent.shape() {
            return Err(tf_core::TfError::ShapeMismatch {
                expected: primal.dims().to_vec(),
                actual: tangent.dims().to_vec(),
            });
        }
        Ok(Self { primal, tangent })
    }

    /// Wrap a constant tensor (tangent = 0).
    pub fn constant(primal: Tensor) -> Self {
        let tangent = primal.zeros_like();
        Self { primal, tangent }
    }

    pub fn jvp(&self) -> &Tensor {
        &self.tangent
    }

    pub fn add(&self, rhs: &DualTensor) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.add(&rhs.primal)?,
            tangent: self.tangent.add(&rhs.tangent)?,
        })
    }

    pub fn sub(&self, rhs: &DualTensor) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.sub(&rhs.primal)?,
            tangent: self.tangent.sub(&rhs.tangent)?,
        })
    }

    pub fn mul(&self, rhs: &DualTensor) -> Result<DualTensor> {
        let primal = self.primal.mul(&rhs.primal)?;
        let tangent = self
            .tangent
            .mul(&rhs.primal)?
            .add(&self.primal.mul(&rhs.tangent)?)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn div(&self, rhs: &DualTensor) -> Result<DualTensor> {
        let primal = self.primal.div(&rhs.primal)?;
        let num = self
            .tangent
            .mul(&rhs.primal)?
            .sub(&self.primal.mul(&rhs.tangent)?)?;
        let tangent = num.div(&rhs.primal.square()?)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn mul_scalar(&self, s: f32) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.mul_scalar(s)?,
            tangent: self.tangent.mul_scalar(s)?,
        })
    }

    pub fn add_scalar(&self, s: f32) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.add_scalar(s)?,
            tangent: self.tangent.clone(),
        })
    }

    pub fn neg(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.neg()?,
            tangent: self.tangent.neg()?,
        })
    }

    pub fn square(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.square()?,
            tangent: self.primal.mul(&self.tangent)?.mul_scalar(2.0)?,
        })
    }

    pub fn pow_scalar(&self, exp: f32) -> Result<DualTensor> {
        let primal = self.primal.pow_scalar(exp)?;
        let local = self.primal.pow_scalar(exp - 1.0)?.mul_scalar(exp)?;
        let tangent = self.tangent.mul(&local)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn sqrt(&self) -> Result<DualTensor> {
        let primal = self.primal.sqrt()?;
        let tangent = self.tangent.div(&primal.mul_scalar(2.0)?)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn exp(&self) -> Result<DualTensor> {
        let primal = self.primal.exp()?;
        let tangent = self.tangent.mul(&primal)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn log(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.log()?,
            tangent: self.tangent.div(&self.primal)?,
        })
    }

    pub fn sin(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.sin()?,
            tangent: self.tangent.mul(&self.primal.cos()?)?,
        })
    }

    pub fn cos(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.cos()?,
            tangent: self.tangent.mul(&self.primal.sin()?.neg()?)?,
        })
    }

    pub fn tanh(&self) -> Result<DualTensor> {
        let primal = self.primal.tanh()?;
        let one_minus = Tensor::scalar(1.0).sub(&primal.square()?)?;
        let tangent = self.tangent.mul(&one_minus)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn sigmoid(&self) -> Result<DualTensor> {
        let primal = self.primal.sigmoid()?;
        let local = primal.mul(&Tensor::scalar(1.0).sub(&primal)?)?;
        let tangent = self.tangent.mul(&local)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn softplus(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.softplus()?,
            tangent: self.tangent.mul(&self.primal.sigmoid()?)?,
        })
    }

    pub fn relu(&self) -> Result<DualTensor> {
        let primal = self.primal.relu()?;
        let mask = self.primal.gt(&Tensor::scalar(0.0))?;
        let tangent = self.tangent.mul(&mask)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn matmul(&self, rhs: &DualTensor) -> Result<DualTensor> {
        let primal = self.primal.matmul(&rhs.primal)?;
        let tangent = self
            .tangent
            .matmul(&rhs.primal)?
            .add(&self.primal.matmul(&rhs.tangent)?)?;
        Ok(DualTensor { primal, tangent })
    }

    pub fn sum(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.sum()?,
            tangent: self.tangent.sum()?,
        })
    }

    pub fn mean(&self) -> Result<DualTensor> {
        Ok(DualTensor {
            primal: self.primal.mean()?,
            tangent: self.tangent.mean()?,
        })
    }

    pub fn softmax(&self, axis: isize) -> Result<DualTensor> {
        let primal = self.primal.softmax(axis)?;
        let dot = primal.mul(&self.tangent)?.sum_axes(&[axis], true)?;
        let tangent = primal.mul(&self.tangent.sub(&dot)?)?;
        Ok(DualTensor { primal, tangent })
    }
}

/// Convenience helper mirroring `tf.autodiff.ForwardAccumulator`:
/// evaluates `f` on `DualTensor(primal, tangent)` and returns `(output_primal, jvp)`.
pub fn forward_jvp<F>(primal: Tensor, tangent: Tensor, f: F) -> Result<(Tensor, Tensor)>
where
    F: FnOnce(&DualTensor) -> Result<DualTensor>,
{
    let dual_in = DualTensor::new(primal, tangent)?;
    let dual_out = f(&dual_in)?;
    Ok((dual_out.primal, dual_out.tangent))
}
