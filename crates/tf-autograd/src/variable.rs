use crate::op::{BackwardOp, TensorId};
use crate::tape::{next_tensor_id, record_op, watch_trainable_var};
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::{Arc, RwLock};
use tf_core::{Padding, Result, Shape, Tensor};

/// A Tensor tracked by `GradientTape` for automatic differentiation.
#[derive(Debug, Clone)]
pub struct TrackedTensor {
    id: TensorId,
    data: Tensor,
}

impl TrackedTensor {
    /// Wrap a raw `Tensor` as a constant `TrackedTensor`.
    pub fn constant(data: Tensor) -> Self {
        Self {
            id: next_tensor_id(),
            data,
        }
    }

    pub(crate) fn from_op(data: Tensor, op: BackwardOp) -> Self {
        let id = next_tensor_id();
        record_op(id, op);
        Self { id, data }
    }

    pub(crate) fn from_var(id: TensorId, data: Tensor) -> Self {
        Self { id, data }
    }

    #[inline]
    pub fn id(&self) -> TensorId {
        self.id
    }

    #[inline]
    pub fn tensor(&self) -> &Tensor {
        &self.data
    }

    #[inline]
    pub fn into_tensor(self) -> Tensor {
        self.data
    }

    #[inline]
    pub fn shape(&self) -> &Shape {
        self.data.shape()
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.data.dims()
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.data.rank()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.data.numel()
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.data.to_vec()
    }

    pub fn to_scalar(&self) -> Result<f32> {
        self.data.to_scalar()
    }

    /// Detach from the computational graph (like `tf.stop_gradient`).
    pub fn stop_gradient(&self) -> Self {
        Self::constant(self.data.clone())
    }

    // ---- Differentiable Operations ----

    pub fn add(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        let out = self.data.add(&other.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Add {
                lhs_id: self.id,
                rhs_id: other.id,
                lhs_shape: self.shape().clone(),
                rhs_shape: other.shape().clone(),
            },
        ))
    }

    pub fn sub(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        let out = self.data.sub(&other.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Sub {
                lhs_id: self.id,
                rhs_id: other.id,
                lhs_shape: self.shape().clone(),
                rhs_shape: other.shape().clone(),
            },
        ))
    }

    pub fn mul(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        let out = self.data.mul(&other.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Mul {
                lhs_id: self.id,
                rhs_id: other.id,
                lhs: self.data.clone(),
                rhs: other.data.clone(),
            },
        ))
    }

    pub fn div(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        let out = self.data.div(&other.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Div {
                lhs_id: self.id,
                rhs_id: other.id,
                lhs: self.data.clone(),
                rhs: other.data.clone(),
            },
        ))
    }

    pub fn add_scalar(&self, s: f32) -> Result<TrackedTensor> {
        self.add(&TrackedTensor::constant(Tensor::scalar(s)))
    }

    pub fn sub_scalar(&self, s: f32) -> Result<TrackedTensor> {
        self.sub(&TrackedTensor::constant(Tensor::scalar(s)))
    }

    pub fn mul_scalar(&self, s: f32) -> Result<TrackedTensor> {
        self.mul(&TrackedTensor::constant(Tensor::scalar(s)))
    }

    pub fn div_scalar(&self, s: f32) -> Result<TrackedTensor> {
        self.div(&TrackedTensor::constant(Tensor::scalar(s)))
    }

    pub fn pow_scalar(&self, exp: f32) -> Result<TrackedTensor> {
        let out = self.data.pow_scalar(exp)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::PowScalar {
                base_id: self.id,
                base: self.data.clone(),
                exp,
            },
        ))
    }

    pub fn neg(&self) -> Result<TrackedTensor> {
        let out = self.data.neg()?;
        Ok(TrackedTensor::from_op(out, BackwardOp::Neg { x_id: self.id }))
    }

    pub fn exp(&self) -> Result<TrackedTensor> {
        let out = self.data.exp()?;
        Ok(TrackedTensor::from_op(
            out.clone(),
            BackwardOp::Exp {
                x_id: self.id,
                out,
            },
        ))
    }

    pub fn log(&self) -> Result<TrackedTensor> {
        let out = self.data.log()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Log {
                x_id: self.id,
                x: self.data.clone(),
            },
        ))
    }

    pub fn sqrt(&self) -> Result<TrackedTensor> {
        let out = self.data.sqrt()?;
        Ok(TrackedTensor::from_op(
            out.clone(),
            BackwardOp::Sqrt {
                x_id: self.id,
                out,
            },
        ))
    }

    pub fn square(&self) -> Result<TrackedTensor> {
        let out = self.data.square()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Square {
                x_id: self.id,
                x: self.data.clone(),
            },
        ))
    }

    pub fn sin(&self) -> Result<TrackedTensor> {
        let out = self.data.sin()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Sin {
                x_id: self.id,
                x: self.data.clone(),
            },
        ))
    }

    pub fn cos(&self) -> Result<TrackedTensor> {
        let out = self.data.cos()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Cos {
                x_id: self.id,
                x: self.data.clone(),
            },
        ))
    }

    pub fn tanh(&self) -> Result<TrackedTensor> {
        let out = self.data.tanh()?;
        Ok(TrackedTensor::from_op(
            out.clone(),
            BackwardOp::Tanh {
                x_id: self.id,
                out,
            },
        ))
    }

    pub fn sigmoid(&self) -> Result<TrackedTensor> {
        let out = self.data.sigmoid()?;
        Ok(TrackedTensor::from_op(
            out.clone(),
            BackwardOp::Sigmoid {
                x_id: self.id,
                out,
            },
        ))
    }

    pub fn relu(&self) -> Result<TrackedTensor> {
        let out = self.data.relu()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Relu {
                x_id: self.id,
                x: self.data.clone(),
            },
        ))
    }

    pub fn leaky_relu(&self, alpha: f32) -> Result<TrackedTensor> {
        let out = self.data.leaky_relu(alpha)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::LeakyRelu {
                x_id: self.id,
                x: self.data.clone(),
                alpha,
            },
        ))
    }

    pub fn gelu(&self) -> Result<TrackedTensor> {
        let out = self.data.gelu()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Gelu {
                x_id: self.id,
                x: self.data.clone(),
            },
        ))
    }

    pub fn clamp(&self, min: f32, max: f32) -> Result<TrackedTensor> {
        let out = self.data.clamp(min, max)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Clamp {
                x_id: self.id,
                x: self.data.clone(),
                min,
                max,
            },
        ))
    }

    pub fn matmul(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        let out = self.data.matmul(&other.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::MatMul {
                lhs_id: self.id,
                rhs_id: other.id,
                lhs: self.data.clone(),
                rhs: other.data.clone(),
            },
        ))
    }

    pub fn reshape(&self, target: &[isize]) -> Result<TrackedTensor> {
        let out = self.data.reshape(target)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Reshape {
                x_id: self.id,
                input_shape: self.shape().clone(),
            },
        ))
    }

    pub fn permute(&self, perm: &[usize]) -> Result<TrackedTensor> {
        let out = self.data.permute(perm)?;
        let mut inv_perm = vec![0usize; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv_perm[p] = i;
        }
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Permute {
                x_id: self.id,
                inv_perm,
            },
        ))
    }

    pub fn transpose(&self) -> Result<TrackedTensor> {
        let perm: Vec<usize> = (0..self.rank()).rev().collect();
        self.permute(&perm)
    }

    pub fn sum(&self) -> Result<TrackedTensor> {
        let out = self.data.sum()?;
        let axes: Vec<usize> = (0..self.rank()).collect();
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Sum {
                x_id: self.id,
                input_shape: self.shape().clone(),
                axes,
                keep_dims: false,
            },
        ))
    }

    pub fn sum_axes(&self, axes: &[isize], keep_dims: bool) -> Result<TrackedTensor> {
        let out = self.data.sum_axes(axes, keep_dims)?;
        let norm: Result<Vec<usize>> = axes
            .iter()
            .map(|&ax| self.shape().normalize_axis(ax))
            .collect();
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Sum {
                x_id: self.id,
                input_shape: self.shape().clone(),
                axes: norm?,
                keep_dims,
            },
        ))
    }

    pub fn mean(&self) -> Result<TrackedTensor> {
        let out = self.data.mean()?;
        let axes: Vec<usize> = (0..self.rank()).collect();
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Mean {
                x_id: self.id,
                input_shape: self.shape().clone(),
                axes,
                keep_dims: false,
                count: self.numel(),
            },
        ))
    }

    pub fn mean_axes(&self, axes: &[isize], keep_dims: bool) -> Result<TrackedTensor> {
        let out = self.data.mean_axes(axes, keep_dims)?;
        let norm: Result<Vec<usize>> = axes
            .iter()
            .map(|&ax| self.shape().normalize_axis(ax))
            .collect();
        let norm = norm?;
        let count: usize = norm.iter().map(|&ax| self.dims()[ax]).product();
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Mean {
                x_id: self.id,
                input_shape: self.shape().clone(),
                axes: norm,
                keep_dims,
                count,
            },
        ))
    }

    pub fn softmax(&self, axis: isize) -> Result<TrackedTensor> {
        let out = self.data.softmax(axis)?;
        Ok(TrackedTensor::from_op(
            out.clone(),
            BackwardOp::Softmax {
                x_id: self.id,
                out,
                axis,
            },
        ))
    }

    pub fn log_softmax(&self, axis: isize) -> Result<TrackedTensor> {
        let out = self.data.log_softmax(axis)?;
        Ok(TrackedTensor::from_op(
            out.clone(),
            BackwardOp::LogSoftmax {
                x_id: self.id,
                out,
                axis,
            },
        ))
    }

    pub fn conv2d(
        &self,
        kernel: &TrackedTensor,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<TrackedTensor> {
        let out = self.data.conv2d(&kernel.data, strides, padding)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Conv2d {
                input_id: self.id,
                kernel_id: kernel.id,
                input: self.data.clone(),
                kernel: kernel.data.clone(),
                strides,
                padding,
            },
        ))
    }

    pub fn max_pool2d(
        &self,
        pool_size: [usize; 2],
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<TrackedTensor> {
        let (out, argmax_indices) = self.data.max_pool2d(pool_size, strides, padding)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::MaxPool2d {
                input_id: self.id,
                input_shape: self.shape().clone(),
                argmax_indices,
            },
        ))
    }

    /// Multiply by a non-differentiable constant mask (used for Dropout).
    pub fn apply_mask(&self, mask: Tensor) -> Result<TrackedTensor> {
        let out = self.data.mul(&mask)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::ScaleMask {
                x_id: self.id,
                mask,
            },
        ))
    }
}

impl From<Tensor> for TrackedTensor {
    fn from(t: Tensor) -> Self {
        TrackedTensor::constant(t)
    }
}

impl Add for &TrackedTensor {
    type Output = TrackedTensor;
    fn add(self, rhs: &TrackedTensor) -> TrackedTensor {
        TrackedTensor::add(self, rhs).expect("TrackedTensor add failed")
    }
}

impl Sub for &TrackedTensor {
    type Output = TrackedTensor;
    fn sub(self, rhs: &TrackedTensor) -> TrackedTensor {
        TrackedTensor::sub(self, rhs).expect("TrackedTensor sub failed")
    }
}

impl Mul for &TrackedTensor {
    type Output = TrackedTensor;
    fn mul(self, rhs: &TrackedTensor) -> TrackedTensor {
        TrackedTensor::mul(self, rhs).expect("TrackedTensor mul failed")
    }
}

impl Div for &TrackedTensor {
    type Output = TrackedTensor;
    fn div(self, rhs: &TrackedTensor) -> TrackedTensor {
        TrackedTensor::div(self, rhs).expect("TrackedTensor div failed")
    }
}

impl Neg for &TrackedTensor {
    type Output = TrackedTensor;
    fn neg(self) -> TrackedTensor {
        TrackedTensor::neg(self).expect("TrackedTensor neg failed")
    }
}

impl fmt::Display for TrackedTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.data)
    }
}

/// Mutable trainable parameter tensor (mirrors `tf.Variable`).
///
/// Cloning a `Variable` creates a shared handle pointing to the same underlying
/// storage and `TensorId`, just like referencing a `tf.Variable` in Python.
#[derive(Debug, Clone)]
pub struct Variable {
    id: TensorId,
    name: String,
    trainable: bool,
    inner: Arc<RwLock<Tensor>>,
}

impl Variable {
    pub fn new(initial: Tensor) -> Self {
        let id = next_tensor_id();
        Self {
            id,
            name: format!("Variable:{}", id.0),
            trainable: true,
            inner: Arc::new(RwLock::new(initial)),
        }
    }

    pub fn named(initial: Tensor, name: impl Into<String>, trainable: bool) -> Self {
        Self {
            id: next_tensor_id(),
            name: name.into(),
            trainable,
            inner: Arc::new(RwLock::new(initial)),
        }
    }

    #[inline]
    pub fn id(&self) -> TensorId {
        self.id
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn is_trainable(&self) -> bool {
        self.trainable
    }

    /// Read the current tensor value as a `TrackedTensor`.
    ///
    /// If `self.is_trainable()` is true, automatically registers this variable
    /// with any active `GradientTape` on the current thread (matching TensorFlow).
    pub fn read(&self) -> TrackedTensor {
        if self.trainable {
            watch_trainable_var(self.id);
        }
        let t = self.inner.read().unwrap().clone();
        TrackedTensor::from_var(self.id, t)
    }

    /// Read the raw underlying `Tensor` without interacting with any `GradientTape`.
    pub fn value(&self) -> Tensor {
        self.inner.read().unwrap().clone()
    }

    pub fn shape(&self) -> Shape {
        self.inner.read().unwrap().shape().clone()
    }

    /// Replace the variable's value (`var.assign(new_value)`).
    pub fn assign(&self, new_value: Tensor) {
        *self.inner.write().unwrap() = new_value;
    }

    /// Subtract `delta` in place (`var.assign_sub(delta)`).
    pub fn assign_sub(&self, delta: &Tensor) -> Result<()> {
        let mut guard = self.inner.write().unwrap();
        *guard = guard.sub(delta)?;
        Ok(())
    }

    /// Add `delta` in place (`var.assign_add(delta)`).
    pub fn assign_add(&self, delta: &Tensor) -> Result<()> {
        let mut guard = self.inner.write().unwrap();
        *guard = guard.add(delta)?;
        Ok(())
    }
}

impl fmt::Display for Variable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = self.value();
        write!(
            f,
            "<tf.Variable '{}' shape={} dtype={} trainable={}>",
            self.name,
            t.shape(),
            t.dtype(),
            self.trainable
        )
    }
}
