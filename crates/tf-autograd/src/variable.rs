use crate::op::{BackwardOp, CustomVjpFn, TensorId};
use crate::tape::{next_tensor_id, record_op, watch_trainable_var};
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::{Arc, RwLock};
use tf_core::{DType, Padding, Result, Shape, SliceArg, Tensor};

/// A Tensor tracked by `GradientTape` for first- and higher-order automatic differentiation.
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

    /// Construct output `TrackedTensor` whose `BackwardOp` references `self` (the output node itself)
    /// so higher-order outer tapes can differentiate through saved outputs like `exp(x)`, `tanh(x)`, `sigmoid(x)`.
    pub(crate) fn from_op_with_self<F>(data: Tensor, make_op: F) -> Self
    where
        F: FnOnce(TrackedTensor) -> BackwardOp,
    {
        let id = next_tensor_id();
        let out = Self { id, data };
        let op = make_op(out.clone());
        record_op(id, op);
        out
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

    #[inline]
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.data.to_vec()
    }

    pub fn to_scalar(&self) -> Result<f32> {
        self.data.to_scalar()
    }

    /// Detach from the computational graph (`tf.stop_gradient`).
    pub fn stop_gradient(&self) -> Self {
        Self::constant(self.data.clone())
    }

    /// Cast to another `DType` (`tf.cast`).
    pub fn cast(&self, target: DType) -> Self {
        Self::constant(self.data.cast(target))
    }

    /// Fancy slicing (`tf.strided_slice`).
    pub fn slice(&self, specs: &[SliceArg]) -> Result<Self> {
        Ok(Self::from_op(
            self.data.slice(specs)?,
            BackwardOp::Slice {
                x_id: self.id,
                input_shape: self.shape().clone(),
                specs: specs.to_vec(),
            },
        ))
    }

    /// Concatenate along an existing axis. Repeated operands contribute once per occurrence.
    pub fn concat(inputs: &[&Self], axis: isize) -> Result<Self> {
        let raw: Vec<_> = inputs.iter().map(|x| x.tensor()).collect();
        let out = Tensor::concat(&raw, axis)?;
        let axis = out.shape().normalize_axis(axis)?;
        let parts = inputs.iter().map(|x| (x.id, x.dims()[axis])).collect();
        Ok(Self::from_op(out, BackwardOp::Concat { axis, parts }))
    }

    /// Boolean masking (`tf.boolean_mask`).
    pub fn boolean_mask(&self, mask: &Tensor) -> Result<Self> {
        Ok(Self::constant(self.data.boolean_mask(mask)?))
    }

    /// Define a custom differentiable operation with a user-supplied VJP (`@tf.custom_gradient`).
    pub fn custom_gradient(
        inputs: &[&TrackedTensor],
        forward_output: Tensor,
        vjp: CustomVjpFn,
    ) -> Self {
        let input_ids = inputs.iter().map(|t| t.id).collect();
        Self::from_op(forward_output, BackwardOp::Custom { input_ids, vjp })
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
                lhs: self.clone(),
                rhs: other.clone(),
            },
        ))
    }

    pub fn div(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        let out = self.data.div(&other.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Div {
                lhs: self.clone(),
                rhs: other.clone(),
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
                base: self.clone(),
                exp,
            },
        ))
    }

    pub fn neg(&self) -> Result<TrackedTensor> {
        let out = self.data.neg()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Neg { x_id: self.id },
        ))
    }

    pub fn exp(&self) -> Result<TrackedTensor> {
        let out = self.data.exp()?;
        Ok(TrackedTensor::from_op_with_self(out, |out_t| {
            BackwardOp::Exp {
                x_id: self.id,
                out: out_t,
            }
        }))
    }

    pub fn log(&self) -> Result<TrackedTensor> {
        let out = self.data.log()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Log { x: self.clone() },
        ))
    }

    pub fn sqrt(&self) -> Result<TrackedTensor> {
        let out = self.data.sqrt()?;
        Ok(TrackedTensor::from_op_with_self(out, |out_t| {
            BackwardOp::Sqrt {
                x_id: self.id,
                out: out_t,
            }
        }))
    }

    pub fn square(&self) -> Result<TrackedTensor> {
        let out = self.data.square()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Square { x: self.clone() },
        ))
    }

    pub fn sin(&self) -> Result<TrackedTensor> {
        let out = self.data.sin()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Sin { x: self.clone() },
        ))
    }

    pub fn cos(&self) -> Result<TrackedTensor> {
        let out = self.data.cos()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Cos { x: self.clone() },
        ))
    }

    pub fn tanh(&self) -> Result<TrackedTensor> {
        let out = self.data.tanh()?;
        Ok(TrackedTensor::from_op_with_self(out, |out_t| {
            BackwardOp::Tanh {
                x_id: self.id,
                out: out_t,
            }
        }))
    }

    pub fn sigmoid(&self) -> Result<TrackedTensor> {
        let out = self.data.sigmoid()?;
        Ok(TrackedTensor::from_op_with_self(out, |out_t| {
            BackwardOp::Sigmoid {
                x_id: self.id,
                out: out_t,
            }
        }))
    }

    pub fn softplus(&self) -> Result<Self> {
        Ok(Self::from_op(
            self.data.softplus()?,
            BackwardOp::Softplus { x: self.clone() },
        ))
    }

    pub fn relu(&self) -> Result<TrackedTensor> {
        let out = self.data.relu()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Relu { x: self.clone() },
        ))
    }

    pub fn leaky_relu(&self, alpha: f32) -> Result<TrackedTensor> {
        let out = self.data.leaky_relu(alpha)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::LeakyRelu {
                x: self.clone(),
                alpha,
            },
        ))
    }

    pub fn gelu(&self) -> Result<TrackedTensor> {
        let out = self.data.gelu()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Gelu { x: self.clone() },
        ))
    }

    pub fn clamp(&self, min: f32, max: f32) -> Result<TrackedTensor> {
        let out = self.data.clamp(min, max)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Clamp {
                x: self.clone(),
                min,
                max,
            },
        ))
    }

    pub fn matmul(&self, other: &TrackedTensor) -> Result<TrackedTensor> {
        self.matmul_on(other, tf_core::Device::Cpu)
    }

    /// Tiled attention with a memory-linear first-order CPU backward pass.
    /// Use the dense operations for higher-order derivatives.
    pub fn flash_attention(
        &self,
        k: &Self,
        v: &Self,
        causal: bool,
        device: tf_core::Device,
    ) -> Result<Self> {
        let y = tf_core::flash_attention(&self.data, &k.data, &v.data, causal, device)?;
        let saved = (self.data.clone(), k.data.clone(), v.data.clone(), y.clone());
        Ok(Self::custom_gradient(
            &[self, k, v],
            y,
            Arc::new(move |dy| {
                let (q, k, v, y) = &saved;
                let grads = tf_core::flash_attention_backward(q, k, v, y, dy.tensor(), causal)?;
                Ok(grads.into_iter().map(Self::constant).collect())
            }),
        ))
    }

    /// Dispatch the forward product explicitly. Backward uses host tensors.
    pub fn matmul_on(&self, other: &Self, device: tf_core::Device) -> Result<Self> {
        let out = self.data.matmul_on(&other.data, device)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::MatMul {
                lhs: self.clone(),
                rhs: other.clone(),
            },
        ))
    }

    /// Differentiable Einstein summation (`tf.einsum`).
    pub fn einsum(equation: &str, operands: &[&TrackedTensor]) -> Result<TrackedTensor> {
        let raw: Vec<&Tensor> = operands.iter().map(|t| &t.data).collect();
        let out = Tensor::einsum(equation, &raw)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Einsum {
                equation: equation.to_string(),
                operands: operands.iter().map(|t| (*t).clone()).collect(),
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

    pub fn transpose_axes(&self, axis0: isize, axis1: isize) -> Result<TrackedTensor> {
        let a0 = self.shape().normalize_axis(axis0)?;
        let a1 = self.shape().normalize_axis(axis1)?;
        let mut perm: Vec<usize> = (0..self.rank()).collect();
        perm.swap(a0, a1);
        self.permute(&perm)
    }

    pub fn transpose(&self) -> Result<TrackedTensor> {
        let perm: Vec<usize> = (0..self.rank()).rev().collect();
        self.permute(&perm)
    }

    pub fn expand_dims(&self, axis: isize) -> Result<TrackedTensor> {
        let out = self.data.expand_dims(axis)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::ExpandDims {
                x_id: self.id,
                axis,
            },
        ))
    }

    pub fn broadcast_to(&self, target_shape: impl Into<Shape>) -> Result<TrackedTensor> {
        let target = target_shape.into();
        let out = self.data.broadcast_to(target)?.contiguous()?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::BroadcastTo {
                x_id: self.id,
                input_shape: self.shape().clone(),
            },
        ))
    }

    /// Differentiable broadcast un-reduction (used in higher-order VJPs).
    pub fn unbroadcast_to(&self, target_shape: &Shape) -> Result<TrackedTensor> {
        if self.shape() == target_shape {
            return Ok(self.clone());
        }
        let mut current = self.clone();
        while current.rank() > target_shape.rank() {
            current = current.sum_axes(&[0], false)?;
        }
        let mut axes_to_sum = Vec::new();
        for (i, (&cur_d, &tgt_d)) in current
            .dims()
            .iter()
            .zip(target_shape.dims().iter())
            .enumerate()
        {
            if tgt_d == 1 && cur_d != 1 {
                axes_to_sum.push(i as isize);
            }
        }
        if !axes_to_sum.is_empty() {
            current = current.sum_axes(&axes_to_sum, true)?;
        }
        Ok(current)
    }

    pub fn where_cond(
        cond: &Tensor,
        x: &TrackedTensor,
        y: &TrackedTensor,
    ) -> Result<TrackedTensor> {
        let out = Tensor::where_cond(cond, &x.data, &y.data)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::WhereCond {
                cond: cond.clone(),
                x_id: x.id,
                y_id: y.id,
                x_shape: x.shape().clone(),
                y_shape: y.shape().clone(),
            },
        ))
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
        let norm = self.shape().normalize_axes(axes)?;
        Ok(TrackedTensor::from_op(
            out,
            BackwardOp::Sum {
                x_id: self.id,
                input_shape: self.shape().clone(),
                axes: norm,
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
        let norm = self.shape().normalize_axes(axes)?;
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
        Ok(TrackedTensor::from_op_with_self(out, |out_t| {
            BackwardOp::Softmax {
                x_id: self.id,
                out: out_t,
                axis,
            }
        }))
    }

    pub fn log_softmax(&self, axis: isize) -> Result<TrackedTensor> {
        let out = self.data.log_softmax(axis)?;
        Ok(TrackedTensor::from_op_with_self(out, |out_t| {
            BackwardOp::LogSoftmax {
                x_id: self.id,
                out: out_t,
                axis,
            }
        }))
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
                input: self.clone(),
                kernel: kernel.clone(),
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

    /// Multiply by a non-differentiable constant mask (used for Dropout & ReLU backward).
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

    pub fn assign(&self, new_value: Tensor) {
        *self.inner.write().unwrap() = new_value;
    }

    /// Subtract `delta` in place via Copy-on-Write (`var.assign_sub(delta)`).
    pub fn assign_sub(&self, delta: &Tensor) -> Result<()> {
        let mut guard = self.inner.write().unwrap();
        guard.sub_inplace(delta)
    }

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
