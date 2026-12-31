use crate::backend::{backend_for, BinaryOp, Padding, ReduceOp, Storage, TensorView, UnaryOp};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Result, TfError};
use crate::rng::with_global_rng;
use crate::shape::Shape;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Serializable snapshot of a Tensor (for model checkpoints and SavedModel-style I/O).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub values: Vec<f32>,
}

/// Core immutable N-dimensional Tensor (analogous to `tf.Tensor`).
///
/// Backed by reference-counted storage (`Arc`) with strided views so operations
/// like `transpose`, `permute`, `squeeze`, `unsqueeze`, and contiguous `reshape`
/// are zero-copy O(1) metadata operations.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Storage,
    shape: Shape,
    strides: Vec<usize>,
    offset: usize,
    dtype: DType,
    device: Device,
}

impl Tensor {
    /// Construct a contiguous tensor from a raw `Vec<f32>` and shape.
    pub fn from_vec(data: Vec<f32>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TfError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        let strides = shape.contiguous_strides();
        Ok(Self {
            storage: Storage::from_vec(data),
            shape,
            strides,
            offset: 0,
            dtype: DType::F32,
            device: Device::Cpu,
        })
    }

    /// Construct a contiguous tensor from a slice and shape.
    pub fn from_slice(data: &[f32], shape: impl Into<Shape>) -> Result<Self> {
        Self::from_vec(data.to_vec(), shape)
    }

    /// Construct a 0-D scalar tensor.
    pub fn scalar(value: f32) -> Self {
        Self {
            storage: Storage::from_vec(vec![value]),
            shape: Shape::scalar(),
            strides: Vec::new(),
            offset: 0,
            dtype: DType::F32,
            device: Device::Cpu,
        }
    }

    /// Construct a 1-D tensor from a slice.
    pub fn from_1d(data: &[f32]) -> Self {
        let n = data.len();
        Self::from_vec(data.to_vec(), [n]).unwrap()
    }

    /// Construct a 2-D tensor from nested row slices.
    pub fn from_2d(rows: &[&[f32]]) -> Result<Self> {
        let r = rows.len();
        if r == 0 {
            return Self::from_vec(Vec::new(), [0, 0]);
        }
        let c = rows[0].len();
        let mut flat = Vec::with_capacity(r * c);
        for row in rows {
            if row.len() != c {
                return Err(TfError::InvalidShape {
                    shape: vec![r, row.len()],
                    reason: format!("ragged 2D input: expected row length {c}"),
                });
            }
            flat.extend_from_slice(row);
        }
        Self::from_vec(flat, [r, c])
    }

    pub fn zeros(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let n = shape.numel();
        Self::from_vec(vec![0.0; n], shape).unwrap()
    }

    pub fn ones(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let n = shape.numel();
        Self::from_vec(vec![1.0; n], shape).unwrap()
    }

    pub fn full(shape: impl Into<Shape>, value: f32) -> Self {
        let shape = shape.into();
        let n = shape.numel();
        Self::from_vec(vec![value; n], shape).unwrap()
    }

    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.shape.clone())
    }

    pub fn ones_like(&self) -> Self {
        Self::ones(self.shape.clone())
    }

    /// Identity matrix of size `n x n`.
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0f32; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self::from_vec(data, [n, n]).unwrap()
    }

    /// 1-D tensor with evenly spaced values in `[start, stop)` stepping by `step`.
    pub fn arange(start: f32, stop: f32, step: f32) -> Result<Self> {
        if step == 0.0 {
            return Err(TfError::InvalidArgument("arange step cannot be zero".into()));
        }
        let mut vals = Vec::new();
        let mut cur = start;
        if step > 0.0 {
            while cur < stop {
                vals.push(cur);
                cur += step;
            }
        } else {
            while cur > stop {
                vals.push(cur);
                cur += step;
            }
        }
        let n = vals.len();
        Self::from_vec(vals, [n])
    }

    /// 1-D tensor with `num` linearly spaced points in `[start, stop]`.
    pub fn linspace(start: f32, stop: f32, num: usize) -> Self {
        if num == 0 {
            return Self::from_vec(Vec::new(), [0]).unwrap();
        }
        if num == 1 {
            return Self::from_vec(vec![start], [1]).unwrap();
        }
        let step = (stop - start) / ((num - 1) as f32);
        let vals: Vec<f32> = (0..num).map(|i| start + (i as f32) * step).collect();
        Self::from_vec(vals, [num]).unwrap()
    }

    /// Uniform random tensor in `[low, high)`.
    pub fn rand_uniform(shape: impl Into<Shape>, low: f32, high: f32) -> Self {
        let shape = shape.into();
        let n = shape.numel();
        let vals = with_global_rng(|rng| (0..n).map(|_| rng.uniform(low, high)).collect());
        Self::from_vec(vals, shape).unwrap()
    }

    /// Normal random tensor `N(mean, std^2)`.
    pub fn rand_normal(shape: impl Into<Shape>, mean: f32, std: f32) -> Self {
        let shape = shape.into();
        let n = shape.numel();
        let vals = with_global_rng(|rng| (0..n).map(|_| rng.normal(mean, std)).collect());
        Self::from_vec(vals, shape).unwrap()
    }

    pub fn from_tensor_data(td: &TensorData) -> Result<Self> {
        let mut t = Self::from_vec(td.values.clone(), td.shape.clone())?;
        t.dtype = td.dtype;
        Ok(t)
    }

    pub fn to_tensor_data(&self) -> Result<TensorData> {
        Ok(TensorData {
            shape: self.shape.dims().to_vec(),
            dtype: self.dtype,
            values: self.to_vec()?,
        })
    }

    // ---- Metadata & Accessors ----

    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.offset == 0 && self.shape.is_contiguous(&self.strides)
    }

    #[inline]
    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            storage: &self.storage,
            shape: &self.shape,
            strides: &self.strides,
            offset: self.offset,
        }
    }

    fn from_storage(storage: Storage, shape: Shape, dtype: DType, device: Device) -> Self {
        let strides = shape.contiguous_strides();
        Self {
            storage,
            shape,
            strides,
            offset: 0,
            dtype,
            device,
        }
    }

    fn ensure_same_device(&self, other: &Tensor) -> Result<()> {
        if self.device != other.device {
            return Err(TfError::DeviceMismatch {
                lhs: self.device,
                rhs: other.device,
            });
        }
        Ok(())
    }

    /// Return a contiguous copy (no-op clone if already contiguous).
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        let backend = backend_for(self.device)?;
        let storage = backend.contiguous(&self.view())?;
        Ok(Self::from_storage(
            storage,
            self.shape.clone(),
            self.dtype,
            self.device,
        ))
    }

    /// Copy tensor elements into a flat row-major `Vec<f32>`.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let c = self.contiguous()?;
        Ok(c.storage.cpu_slice()?[..c.numel()].to_vec())
    }

    /// Extract single scalar value from a 0-D or 1-element tensor.
    pub fn to_scalar(&self) -> Result<f32> {
        if self.numel() != 1 {
            return Err(TfError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "to_scalar requires a tensor with exactly 1 element".into(),
            });
        }
        Ok(self.storage.cpu_slice()?[self.offset])
    }

    // ---- Shape / View Operations ----

    /// Reshape tensor (supports a single `-1` inferred dimension, like `tf.reshape`).
    pub fn reshape(&self, target: &[isize]) -> Result<Self> {
        let new_shape = self.shape.resolve_reshape(target)?;
        let base = if self.is_contiguous() {
            self.clone()
        } else {
            self.contiguous()?
        };
        let new_strides = new_shape.contiguous_strides();
        Ok(Self {
            storage: base.storage,
            shape: new_shape,
            strides: new_strides,
            offset: base.offset,
            dtype: base.dtype,
            device: base.device,
        })
    }

    /// Zero-copy axis permutation (like `tf.transpose(x, perm=...)`).
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let rank = self.rank();
        if perm.len() != rank {
            return Err(TfError::InvalidArgument(format!(
                "permute expects {rank} axes, got {}",
                perm.len()
            )));
        }
        let mut seen = vec![false; rank];
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        for &p in perm {
            if p >= rank || seen[p] {
                return Err(TfError::InvalidArgument(format!(
                    "invalid permutation {perm:?} for rank {rank}"
                )));
            }
            seen[p] = true;
            new_dims.push(self.dims()[p]);
            new_strides.push(self.strides[p]);
        }
        Ok(Self {
            storage: self.storage.clone(),
            shape: Shape::new(new_dims),
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Swap two axes (zero-copy).
    pub fn transpose_axes(&self, axis0: isize, axis1: isize) -> Result<Self> {
        let a0 = self.shape.normalize_axis(axis0)?;
        let a1 = self.shape.normalize_axis(axis1)?;
        let mut perm: Vec<usize> = (0..self.rank()).collect();
        perm.swap(a0, a1);
        self.permute(&perm)
    }

    /// Standard transpose (reverses all axes for rank != 2, swaps last two for 2D).
    pub fn transpose(&self) -> Result<Self> {
        let perm: Vec<usize> = (0..self.rank()).rev().collect();
        self.permute(&perm)
    }

    /// Insert a dimension of size 1 at `axis` (like `tf.expand_dims`).
    pub fn expand_dims(&self, axis: isize) -> Result<Self> {
        let new_rank = self.rank() + 1;
        let norm = if axis < 0 {
            axis + new_rank as isize
        } else {
            axis
        };
        if norm < 0 || norm >= new_rank as isize {
            return Err(TfError::InvalidAxis {
                axis,
                rank: self.rank(),
            });
        }
        let idx = norm as usize;
        let mut dims = self.dims().to_vec();
        let mut strides = self.strides.clone();
        let inserted_stride = if idx < self.rank() {
            self.strides[idx] * self.dims()[idx]
        } else {
            1
        };
        dims.insert(idx, 1);
        strides.insert(idx, inserted_stride);
        Ok(Self {
            storage: self.storage.clone(),
            shape: Shape::new(dims),
            strides,
            offset: self.offset,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Remove dimensions of size 1 (all of them if `axis` is `None`, or a specific axis).
    pub fn squeeze(&self, axis: Option<isize>) -> Result<Self> {
        let mut dims = Vec::new();
        let mut strides = Vec::new();
        match axis {
            None => {
                for (&d, &s) in self.dims().iter().zip(self.strides.iter()) {
                    if d != 1 {
                        dims.push(d);
                        strides.push(s);
                    }
                }
            }
            Some(ax) => {
                let idx = self.shape.normalize_axis(ax)?;
                if self.dims()[idx] != 1 {
                    return Err(TfError::InvalidArgument(format!(
                        "cannot squeeze axis {idx} with dimension {}",
                        self.dims()[idx]
                    )));
                }
                for (i, (&d, &s)) in self.dims().iter().zip(self.strides.iter()).enumerate() {
                    if i != idx {
                        dims.push(d);
                        strides.push(s);
                    }
                }
            }
        }
        Ok(Self {
            storage: self.storage.clone(),
            shape: Shape::new(dims),
            strides,
            offset: self.offset,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Zero-copy broadcast view to `target_shape`.
    pub fn broadcast_to(&self, target_shape: impl Into<Shape>) -> Result<Self> {
        let target = target_shape.into();
        let new_strides = self.shape.broadcast_strides(&self.strides, &target)?;
        Ok(Self {
            storage: self.storage.clone(),
            shape: target,
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Slice along axis 0 (e.g. selecting a mini-batch `[start..end, ...]`).
    pub fn slice_rows(&self, start: usize, end: usize) -> Result<Self> {
        if self.rank() == 0 {
            return Err(TfError::InvalidArgument("cannot slice a scalar tensor".into()));
        }
        let n0 = self.dims()[0];
        if start > end || end > n0 {
            return Err(TfError::IndexOutOfBounds {
                index: end,
                dim: n0,
            });
        }
        let mut new_dims = self.dims().to_vec();
        new_dims[0] = end - start;
        let new_offset = self.offset + start * self.strides[0];
        Ok(Self {
            storage: self.storage.clone(),
            shape: Shape::new(new_dims),
            strides: self.strides.clone(),
            offset: new_offset,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Gather rows along axis 0 by integer indices (like `tf.gather(x, indices, axis=0)`).
    pub fn gather_rows(&self, indices: &[usize]) -> Result<Self> {
        if self.rank() == 0 {
            return Err(TfError::InvalidArgument("cannot gather from scalar".into()));
        }
        let c = self.contiguous()?;
        let data = c.storage.cpu_slice()?;
        let n0 = c.dims()[0];
        let row_size: usize = c.dims()[1..].iter().product();
        let mut out = Vec::with_capacity(indices.len() * row_size);
        for &idx in indices {
            if idx >= n0 {
                return Err(TfError::IndexOutOfBounds { index: idx, dim: n0 });
            }
            out.extend_from_slice(&data[idx * row_size..(idx + 1) * row_size]);
        }
        let mut out_dims = c.dims().to_vec();
        out_dims[0] = indices.len();
        Self::from_vec(out, out_dims)
    }

    /// Concatenate tensors along `axis` (like `tf.concat`).
    pub fn concat(tensors: &[&Tensor], axis: isize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(TfError::InvalidArgument("concat requires at least one tensor".into()));
        }
        let first = tensors[0];
        let ax = first.shape.normalize_axis(axis)?;
        let rank = first.rank();
        let mut total_ax = 0usize;
        for t in tensors {
            if t.rank() != rank {
                return Err(TfError::ShapeMismatch {
                    expected: first.dims().to_vec(),
                    actual: t.dims().to_vec(),
                });
            }
            for d in 0..rank {
                if d != ax && t.dims()[d] != first.dims()[d] {
                    return Err(TfError::ShapeMismatch {
                        expected: first.dims().to_vec(),
                        actual: t.dims().to_vec(),
                    });
                }
            }
            total_ax += t.dims()[ax];
        }

        let mut out_dims = first.dims().to_vec();
        out_dims[ax] = total_ax;
        let outer: usize = out_dims[..ax].iter().product();
        let inner: usize = out_dims[ax + 1..].iter().product();

        let contigs: Result<Vec<Vec<f32>>> = tensors.iter().map(|t| t.to_vec()).collect();
        let contigs = contigs?;
        let mut out = Vec::with_capacity(out_dims.iter().product());

        for o in 0..outer {
            for (t, vec_data) in tensors.iter().zip(contigs.iter()) {
                let chunk_len = t.dims()[ax] * inner;
                let start = o * chunk_len;
                out.extend_from_slice(&vec_data[start..start + chunk_len]);
            }
        }
        Self::from_vec(out, out_dims)
    }

    /// Stack tensors along a new axis (like `tf.stack`).
    pub fn stack(tensors: &[&Tensor], axis: isize) -> Result<Self> {
        let expanded: Result<Vec<Tensor>> = tensors.iter().map(|t| t.expand_dims(axis)).collect();
        let expanded = expanded?;
        let refs: Vec<&Tensor> = expanded.iter().collect();
        Self::concat(&refs, axis)
    }

    // ---- Elementwise Binary Operations ----

    fn binary_op(&self, op: BinaryOp, other: &Tensor) -> Result<Self> {
        self.ensure_same_device(other)?;
        let out_shape = self.shape.broadcast_with(&other.shape)?;
        let backend = backend_for(self.device)?;
        let storage = backend.binary_op(op, &self.view(), &other.view(), &out_shape)?;
        Ok(Self::from_storage(storage, out_shape, self.dtype, self.device))
    }

    pub fn add(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Add, other)
    }
    pub fn sub(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Sub, other)
    }
    pub fn mul(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Mul, other)
    }
    pub fn div(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Div, other)
    }
    pub fn pow(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Pow, other)
    }
    pub fn maximum(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Max, other)
    }
    pub fn minimum(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Min, other)
    }
    pub fn eq_tensor(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Eq, other)
    }
    pub fn gt(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Gt, other)
    }
    pub fn lt(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Lt, other)
    }
    pub fn ge(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Ge, other)
    }
    pub fn le(&self, other: &Tensor) -> Result<Self> {
        self.binary_op(BinaryOp::Le, other)
    }

    pub fn add_scalar(&self, s: f32) -> Result<Self> {
        self.add(&Tensor::scalar(s))
    }
    pub fn sub_scalar(&self, s: f32) -> Result<Self> {
        self.sub(&Tensor::scalar(s))
    }
    pub fn mul_scalar(&self, s: f32) -> Result<Self> {
        self.mul(&Tensor::scalar(s))
    }
    pub fn div_scalar(&self, s: f32) -> Result<Self> {
        self.div(&Tensor::scalar(s))
    }
    pub fn pow_scalar(&self, s: f32) -> Result<Self> {
        self.pow(&Tensor::scalar(s))
    }

    pub fn where_cond(cond: &Tensor, x: &Tensor, y: &Tensor) -> Result<Self> {
        cond.ensure_same_device(x)?;
        cond.ensure_same_device(y)?;
        let out_shape = cond
            .shape
            .broadcast_with(&x.shape)?
            .broadcast_with(&y.shape)?;
        let backend = backend_for(cond.device)?;
        let storage = backend.where_cond(&cond.view(), &x.view(), &y.view(), &out_shape)?;
        Ok(Self::from_storage(storage, out_shape, x.dtype, x.device))
    }

    // ---- Elementwise Unary Operations ----

    fn unary_op(&self, op: UnaryOp) -> Result<Self> {
        let backend = backend_for(self.device)?;
        let storage = backend.unary_op(op, &self.view())?;
        Ok(Self::from_storage(
            storage,
            self.shape.clone(),
            self.dtype,
            self.device,
        ))
    }

    pub fn neg(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Neg)
    }
    pub fn abs(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Abs)
    }
    pub fn sqrt(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sqrt)
    }
    pub fn exp(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Exp)
    }
    pub fn log(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Log)
    }
    pub fn sin(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sin)
    }
    pub fn cos(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Cos)
    }
    pub fn tanh(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Tanh)
    }
    pub fn sigmoid(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sigmoid)
    }
    pub fn relu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Relu)
    }
    pub fn square(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Square)
    }
    pub fn recip(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Recip)
    }
    pub fn gelu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Gelu)
    }

    pub fn leaky_relu(&self, alpha: f32) -> Result<Self> {
        let backend = backend_for(self.device)?;
        let storage = backend.leaky_relu(&self.view(), alpha)?;
        Ok(Self::from_storage(
            storage,
            self.shape.clone(),
            self.dtype,
            self.device,
        ))
    }

    pub fn clamp(&self, min: f32, max: f32) -> Result<Self> {
        let backend = backend_for(self.device)?;
        let storage = backend.clamp(&self.view(), min, max)?;
        Ok(Self::from_storage(
            storage,
            self.shape.clone(),
            self.dtype,
            self.device,
        ))
    }

    // ---- Linear Algebra ----

    /// Matrix multiplication supporting 2D `[M, K] @ [K, N]` and batched N-D `[..., M, K] @ [..., K, N]`.
    pub fn matmul(&self, other: &Tensor) -> Result<Self> {
        self.ensure_same_device(other)?;
        if self.rank() < 2 || other.rank() < 2 {
            return Err(TfError::MatMulError {
                lhs: self.dims().to_vec(),
                rhs: other.dims().to_vec(),
            });
        }
        let a_d = self.dims();
        let b_d = other.dims();
        let m = a_d[a_d.len() - 2];
        let k1 = a_d[a_d.len() - 1];
        let k2 = b_d[b_d.len() - 2];
        let n = b_d[b_d.len() - 1];
        if k1 != k2 {
            return Err(TfError::MatMulError {
                lhs: a_d.to_vec(),
                rhs: b_d.to_vec(),
            });
        }
        let batch_a = Shape::new(a_d[..a_d.len() - 2].to_vec());
        let batch_b = Shape::new(b_d[..b_d.len() - 2].to_vec());
        let batch_out = batch_a.broadcast_with(&batch_b)?;
        let mut out_dims = batch_out.dims().to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);

        let backend = backend_for(self.device)?;
        let storage = backend.matmul(&self.view(), &other.view(), &out_shape)?;
        Ok(Self::from_storage(storage, out_shape, self.dtype, self.device))
    }

    // ---- Reductions ----

    fn reduce_impl(&self, op: ReduceOp, axes: Option<&[isize]>, keep_dims: bool) -> Result<Self> {
        let rank = self.rank();
        let norm_axes: Vec<usize> = match axes {
            None => (0..rank).collect(),
            Some(ax_list) => {
                let mut v = Vec::with_capacity(ax_list.len());
                for &ax in ax_list {
                    let na = self.shape.normalize_axis(ax)?;
                    if !v.contains(&na) {
                        v.push(na);
                    }
                }
                v.sort_unstable();
                v
            }
        };

        let mut out_dims = Vec::new();
        for d in 0..rank {
            if norm_axes.contains(&d) {
                if keep_dims {
                    out_dims.push(1);
                }
            } else {
                out_dims.push(self.dims()[d]);
            }
        }
        let out_shape = Shape::new(out_dims);
        let backend = backend_for(self.device)?;
        let storage = backend.reduce(op, &self.view(), &norm_axes, &out_shape)?;
        Ok(Self::from_storage(storage, out_shape, self.dtype, self.device))
    }

    pub fn sum(&self) -> Result<Self> {
        self.reduce_impl(ReduceOp::Sum, None, false)
    }

    pub fn sum_axes(&self, axes: &[isize], keep_dims: bool) -> Result<Self> {
        self.reduce_impl(ReduceOp::Sum, Some(axes), keep_dims)
    }

    pub fn mean(&self) -> Result<Self> {
        self.reduce_impl(ReduceOp::Mean, None, false)
    }

    pub fn mean_axes(&self, axes: &[isize], keep_dims: bool) -> Result<Self> {
        self.reduce_impl(ReduceOp::Mean, Some(axes), keep_dims)
    }

    pub fn max_all(&self) -> Result<Self> {
        self.reduce_impl(ReduceOp::Max, None, false)
    }

    pub fn max_axes(&self, axes: &[isize], keep_dims: bool) -> Result<Self> {
        self.reduce_impl(ReduceOp::Max, Some(axes), keep_dims)
    }

    pub fn min_all(&self) -> Result<Self> {
        self.reduce_impl(ReduceOp::Min, None, false)
    }

    pub fn min_axes(&self, axes: &[isize], keep_dims: bool) -> Result<Self> {
        self.reduce_impl(ReduceOp::Min, Some(axes), keep_dims)
    }

    pub fn argmax(&self, axis: isize) -> Result<(Vec<usize>, Shape)> {
        let ax = self.shape.normalize_axis(axis)?;
        let backend = backend_for(self.device)?;
        backend.argmax(&self.view(), ax)
    }

    /// Numerically stable softmax along `axis` (like `tf.nn.softmax`).
    pub fn softmax(&self, axis: isize) -> Result<Self> {
        let max_vals = self.max_axes(&[axis], true)?;
        let shifted = self.sub(&max_vals)?;
        let exp_vals = shifted.exp()?;
        let sum_exp = exp_vals.sum_axes(&[axis], true)?;
        exp_vals.div(&sum_exp)
    }

    /// Numerically stable log-softmax along `axis` (like `tf.nn.log_softmax`).
    pub fn log_softmax(&self, axis: isize) -> Result<Self> {
        let max_vals = self.max_axes(&[axis], true)?;
        let shifted = self.sub(&max_vals)?;
        let log_sum_exp = shifted.exp()?.sum_axes(&[axis], true)?.log()?;
        shifted.sub(&log_sum_exp)
    }

    /// Reduce a gradient tensor back to `target_shape` by summing over broadcast axes.
    pub fn unbroadcast_to(&self, target_shape: &Shape) -> Result<Self> {
        if &self.shape == target_shape {
            return Ok(self.clone());
        }
        let mut current = self.clone();
        // Sum out leading dimensions added by broadcasting
        while current.rank() > target_shape.rank() {
            current = current.sum_axes(&[0], false)?;
        }
        // Sum out axes where target dim is 1 and current dim > 1
        let mut axes_to_sum = Vec::new();
        for (i, (&cur_d, &tgt_d)) in current
            .dims()
            .iter()
            .zip(target_shape.dims().iter())
            .enumerate()
        {
            if tgt_d == 1 && cur_d > 1 {
                axes_to_sum.push(i as isize);
            }
        }
        if !axes_to_sum.is_empty() {
            current = current.sum_axes(&axes_to_sum, true)?;
        }
        Ok(current)
    }

    // ---- Vision / NN Spatial Operations (NHWC like TensorFlow) ----

    pub fn conv2d(
        &self,
        kernel: &Tensor,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Self> {
        self.ensure_same_device(kernel)?;
        let backend = backend_for(self.device)?;
        let (storage, out_shape) =
            backend.conv2d_nhwc(&self.view(), &kernel.view(), strides, padding)?;
        Ok(Self::from_storage(storage, out_shape, self.dtype, self.device))
    }

    pub fn conv2d_backward_input(
        grad_out: &Tensor,
        kernel: &Tensor,
        input_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Self> {
        let backend = backend_for(grad_out.device)?;
        let storage = backend.conv2d_nhwc_backward_input(
            &grad_out.view(),
            &kernel.view(),
            input_shape,
            strides,
            padding,
        )?;
        Ok(Self::from_storage(
            storage,
            input_shape.clone(),
            grad_out.dtype,
            grad_out.device,
        ))
    }

    pub fn conv2d_backward_kernel(
        input: &Tensor,
        grad_out: &Tensor,
        kernel_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Self> {
        let backend = backend_for(input.device)?;
        let storage = backend.conv2d_nhwc_backward_kernel(
            &input.view(),
            &grad_out.view(),
            kernel_shape,
            strides,
            padding,
        )?;
        Ok(Self::from_storage(
            storage,
            kernel_shape.clone(),
            input.dtype,
            input.device,
        ))
    }

    pub fn max_pool2d(
        &self,
        pool_size: [usize; 2],
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Self, Vec<usize>)> {
        let backend = backend_for(self.device)?;
        let (storage, out_shape, argmax) =
            backend.max_pool2d_nhwc(&self.view(), pool_size, strides, padding)?;
        Ok((
            Self::from_storage(storage, out_shape, self.dtype, self.device),
            argmax,
        ))
    }

    pub fn max_pool2d_backward(
        grad_out: &Tensor,
        argmax_indices: &[usize],
        input_shape: &Shape,
    ) -> Result<Self> {
        let backend = backend_for(grad_out.device)?;
        let storage =
            backend.max_pool2d_nhwc_backward(&grad_out.view(), argmax_indices, input_shape)?;
        Ok(Self::from_storage(
            storage,
            input_shape.clone(),
            grad_out.dtype,
            grad_out.device,
        ))
    }
}

// ---- Standard Rust Arithmetic Operator Overloads ----

impl Add for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        Tensor::add(self, rhs).expect("Tensor addition failed")
    }
}

impl Sub for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        Tensor::sub(self, rhs).expect("Tensor subtraction failed")
    }
}

impl Mul for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        Tensor::mul(self, rhs).expect("Tensor multiplication failed")
    }
}

impl Div for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        Tensor::div(self, rhs).expect("Tensor division failed")
    }
}

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self).expect("Tensor negation failed")
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vals = self.to_vec().unwrap_or_default();
        write!(f, "tf.Tensor(")?;
        if self.shape.is_scalar() && vals.len() == 1 {
            write!(f, "{:.4}", vals[0])?;
        } else if vals.len() <= 16 {
            write!(f, "[")?;
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{v:.4}")?;
            }
            write!(f, "]")?;
        } else {
            write!(
                f,
                "[{:.4}, {:.4}, {:.4}, ..., {:.4}, {:.4}]",
                vals[0],
                vals[1],
                vals[2],
                vals[vals.len() - 2],
                vals[vals.len() - 1]
            )?;
        }
        write!(f, ", shape={}, dtype={})", self.shape, self.dtype)
    }
}
