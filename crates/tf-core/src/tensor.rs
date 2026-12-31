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
        let buf = crate::allocator::PooledF32::zeros(n);
        Self::from_storage(
            Storage::from_pooled_f32(buf),
            shape,
            DType::F32,
            Device::Cpu,
        )
    }

    pub fn ones(shape: impl Into<Shape>) -> Self {
        Self::full(shape, 1.0)
    }

    pub fn full(shape: impl Into<Shape>, value: f32) -> Self {
        let shape = shape.into();
        let n = shape.numel();
        let mut buf = crate::allocator::PooledF32::zeros(n);
        buf.as_mut_slice().fill(value);
        Self::from_storage(
            Storage::from_pooled_f32(buf),
            shape,
            DType::F32,
            Device::Cpu,
        )
    }

    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.shape.clone()).cast(self.dtype)
    }

    pub fn ones_like(&self) -> Self {
        Self::ones(self.shape.clone()).cast(self.dtype)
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
            return Err(TfError::InvalidArgument(
                "arange step cannot be zero".into(),
            ));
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
        let t = Self::from_vec(td.values.clone(), td.shape.clone())?;
        if td.dtype == DType::F32 {
            Ok(t)
        } else {
            Ok(t.cast(td.dtype))
        }
    }

    /// Construct a `float64` tensor.
    pub fn from_vec_f64(data: Vec<f64>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TfError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        Ok(Self::from_storage(
            Storage::from_f64(data),
            shape,
            DType::F64,
            Device::Cpu,
        ))
    }

    /// Construct an `int32` tensor.
    pub fn from_vec_i32(data: Vec<i32>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TfError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        Ok(Self::from_storage(
            Storage::from_i32(data),
            shape,
            DType::I32,
            Device::Cpu,
        ))
    }

    /// Construct an `int64` tensor.
    pub fn from_vec_i64(data: Vec<i64>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TfError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        Ok(Self::from_storage(
            Storage::from_i64(data),
            shape,
            DType::I64,
            Device::Cpu,
        ))
    }

    /// Construct a `uint8` tensor.
    pub fn from_vec_u8(data: Vec<u8>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TfError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        Ok(Self::from_storage(
            Storage::from_u8(data),
            shape,
            DType::U8,
            Device::Cpu,
        ))
    }

    /// Construct a `bool` tensor.
    pub fn from_vec_bool(data: Vec<bool>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TfError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        Ok(Self::from_storage(
            Storage::from_bool(data),
            shape,
            DType::Bool,
            Device::Cpu,
        ))
    }

    /// Cast this tensor to `target` DType (`tf.cast`).
    pub fn cast(&self, target: DType) -> Self {
        if self.dtype == target {
            return self.clone();
        }
        let c = self.contiguous().expect("contiguous failed during cast");
        let new_storage = c.storage.cast(target);
        Self::from_storage(new_storage, c.shape, target, c.device)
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

    /// Reference count of the underlying storage buffer (1 means uniquely owned, eligible for COW in-place ops).
    #[inline]
    pub fn ref_count(&self) -> usize {
        self.storage.ref_count()
    }

    #[inline]
    pub(crate) fn storage(&self) -> &Storage {
        &self.storage
    }

    #[inline]
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub(crate) fn from_parts(storage: Storage, shape: Shape, dtype: DType, device: Device) -> Self {
        Self::from_storage(storage, shape, dtype, device)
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

    /// Zero-copy borrow of contiguous `f32` memory (returns `None` if non-contiguous or not `F32`).
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        if self.is_contiguous() && self.dtype == DType::F32 {
            self.storage.cpu_slice().ok().map(|s| &s[..self.numel()])
        } else {
            None
        }
    }

    /// Copy tensor elements into a flat row-major `Vec<f32>` (converting from any `DType`).
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let c = self.contiguous()?;
        if c.dtype == DType::F32 {
            Ok(c.storage.cpu_slice()?[..c.numel()].to_vec())
        } else {
            Ok(c.storage.to_f32_vec()[..c.numel()].to_vec())
        }
    }

    /// Copy tensor elements into `Vec<f64>` (preserving full 64-bit precision for `F64`/`I64`).
    pub fn to_vec_f64(&self) -> Result<Vec<f64>> {
        let c = self.contiguous()?;
        Ok(c.storage.to_f64_vec()[..c.numel()].to_vec())
    }

    pub fn to_vec_i64(&self) -> Result<Vec<i64>> {
        let c = self.contiguous()?;
        match c.storage.cpu_buffer()? {
            crate::backend::CpuBuffer::I64(v) => Ok(v[..c.numel()].to_vec()),
            crate::backend::CpuBuffer::I32(v) => {
                Ok(v[..c.numel()].iter().map(|&x| x as i64).collect())
            }
            _ => Ok(c.storage.to_f64_vec()[..c.numel()]
                .iter()
                .map(|&x| x as i64)
                .collect()),
        }
    }

    pub fn to_vec_bool(&self) -> Result<Vec<bool>> {
        let c = self.contiguous()?;
        match c.storage.cpu_buffer()? {
            crate::backend::CpuBuffer::Bool(v) => Ok(v[..c.numel()].to_vec()),
            _ => Ok(c.storage.to_f64_vec()[..c.numel()]
                .iter()
                .map(|&x| x != 0.0)
                .collect()),
        }
    }

    /// Extract single scalar value from a 0-D or 1-element tensor as `f32`.
    pub fn to_scalar(&self) -> Result<f32> {
        if self.numel() != 1 {
            return Err(TfError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "to_scalar requires a tensor with exactly 1 element".into(),
            });
        }
        Ok(self.storage.get_f64(self.offset) as f32)
    }

    /// Extract single scalar value as `f64`.
    pub fn to_scalar_f64(&self) -> Result<f64> {
        if self.numel() != 1 {
            return Err(TfError::InvalidShape {
                shape: self.dims().to_vec(),
                reason: "to_scalar_f64 requires a tensor with exactly 1 element".into(),
            });
        }
        Ok(self.storage.get_f64(self.offset))
    }

    // ---- Copy-on-Write In-Place Mutations (Zero-Allocation when ref_count == 1) ----

    /// Ensure this tensor is contiguous and uniquely owned (COW), then apply `f` to `f32` elements in place.
    fn cow_mutate_f32<F: FnOnce(&mut [f32])>(&mut self, f: F) -> Result<()> {
        if !self.is_contiguous() {
            *self = self.contiguous()?;
        }
        let n = self.numel();
        let slice = self.storage.make_mut_f32()?;
        f(&mut slice[..n]);
        Ok(())
    }

    /// In-place ReLU via Copy-on-Write (`Arc::make_mut`). Zero allocation when uniquely owned.
    pub fn relu_inplace(&mut self) -> Result<()> {
        self.cow_mutate_f32(|s| {
            for x in s {
                if *x < 0.0 {
                    *x = 0.0;
                }
            }
        })
    }

    /// In-place scalar addition via Copy-on-Write.
    pub fn add_scalar_inplace(&mut self, val: f32) -> Result<()> {
        self.cow_mutate_f32(|s| {
            for x in s {
                *x += val;
            }
        })
    }

    /// In-place scalar multiplication via Copy-on-Write.
    pub fn mul_scalar_inplace(&mut self, val: f32) -> Result<()> {
        self.cow_mutate_f32(|s| {
            for x in s {
                *x *= val;
            }
        })
    }

    /// In-place subtraction of a same-shape contiguous `F32` tensor via Copy-on-Write.
    pub fn sub_inplace(&mut self, rhs: &Tensor) -> Result<()> {
        if self.shape == rhs.shape && self.dtype == DType::F32 && rhs.dtype == DType::F32 {
            let rhs_c = rhs.contiguous()?;
            let rhs_s = rhs_c.storage.cpu_slice()?;
            self.cow_mutate_f32(|s| {
                for (a, &b) in s.iter_mut().zip(rhs_s.iter()) {
                    *a -= b;
                }
            })
        } else {
            *self = self.sub(rhs)?;
            Ok(())
        }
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
            return Err(TfError::InvalidArgument(
                "cannot slice a scalar tensor".into(),
            ));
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
        let n0 = c.dims()[0];
        let row_size: usize = c.dims()[1..].iter().product();
        if let Some(&index) = indices.iter().find(|&&i| i >= n0) {
            return Err(TfError::IndexOutOfBounds { index, dim: n0 });
        }
        let mut out_dims = c.dims().to_vec();
        out_dims[0] = indices.len();
        if c.dtype() != DType::F32 {
            let offsets: Vec<_> = indices
                .iter()
                .flat_map(|&i| i * row_size..(i + 1) * row_size)
                .collect();
            return Ok(Self::from_storage(
                c.storage.gather_indices(&offsets),
                out_dims.into(),
                c.dtype(),
                c.device(),
            ));
        }
        let data = c.storage.cpu_slice()?;
        let mut out = Vec::with_capacity(indices.len() * row_size);
        for &idx in indices {
            out.extend_from_slice(&data[idx * row_size..(idx + 1) * row_size]);
        }
        Self::from_vec(out, out_dims)
    }

    /// Concatenate tensors along `axis` (like `tf.concat`).
    pub fn concat(tensors: &[&Tensor], axis: isize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(TfError::InvalidArgument(
                "concat requires at least one tensor".into(),
            ));
        }
        let first = tensors[0];
        let ax = first.shape.normalize_axis(axis)?;
        let rank = first.rank();
        let mut total_ax = 0usize;
        for t in tensors {
            first.ensure_same_device(t)?;
            if t.dtype() != first.dtype() {
                return Err(TfError::DTypeMismatch {
                    expected: first.dtype(),
                    actual: t.dtype(),
                });
            }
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

        // Copy blocks in their native representation, including I64 and half bits.
        use crate::backend::CpuBuffer;
        let contigs = tensors
            .iter()
            .map(|t| t.contiguous())
            .collect::<Result<Vec<_>>>()?;
        let buffers = contigs
            .iter()
            .map(|t| t.storage.cpu_buffer())
            .collect::<Result<Vec<_>>>()?;
        macro_rules! join {
            ($variant:ident, $constructor:ident) => {{
                let mut out = Vec::with_capacity(out_dims.iter().product());
                for o in 0..outer {
                    for (t, buffer) in tensors.iter().zip(&buffers) {
                        let CpuBuffer::$variant(values) = buffer else {
                            unreachable!("validated concat dtype")
                        };
                        let len = t.dims()[ax] * inner;
                        out.extend_from_slice(&values.as_slice()[o * len..(o + 1) * len]);
                    }
                }
                Storage::$constructor(out)
            }};
        }
        let storage = match first.dtype() {
            DType::F16 => join!(F16, from_f16_bits),
            DType::BF16 => join!(BF16, from_bf16_bits),
            DType::F32 => join!(F32, from_vec),
            DType::F64 => join!(F64, from_f64),
            DType::I32 => join!(I32, from_i32),
            DType::I64 => join!(I64, from_i64),
            DType::U8 => join!(U8, from_u8),
            DType::Bool => join!(Bool, from_bool),
        };
        Ok(Self::from_storage(
            storage,
            out_dims.into(),
            first.dtype(),
            first.device(),
        ))
    }

    /// Stack tensors along a new axis (like `tf.stack`).
    pub fn stack(tensors: &[&Tensor], axis: isize) -> Result<Self> {
        let expanded: Result<Vec<Tensor>> = tensors.iter().map(|t| t.expand_dims(axis)).collect();
        let expanded = expanded?;
        let refs: Vec<&Tensor> = expanded.iter().collect();
        Self::concat(&refs, axis)
    }

    // ---- Elementwise Binary Operations ----

    fn checked_integers(
        values: impl Iterator<Item = Option<i64>>,
        shape: Shape,
        dtype: DType,
    ) -> Result<Self> {
        let error = || {
            TfError::InvalidArgument(format!(
                "integer operation overflow or invalid operand for {dtype}"
            ))
        };
        let values = values.map(|v| v.ok_or_else(error));
        match dtype {
            DType::I64 => Self::from_vec_i64(values.collect::<Result<_>>()?, shape),
            DType::I32 => Self::from_vec_i32(
                values
                    .map(|v| i32::try_from(v?).map_err(|_| error()))
                    .collect::<Result<_>>()?,
                shape,
            ),
            DType::U8 => Self::from_vec_u8(
                values
                    .map(|v| u8::try_from(v?).map_err(|_| error()))
                    .collect::<Result<_>>()?,
                shape,
            ),
            _ => Err(error()),
        }
    }

    fn integer_binary(&self, op: BinaryOp, other: &Tensor, shape: Shape) -> Result<Self> {
        let a = self.broadcast_to(shape.clone())?.to_vec_i64()?;
        let b = other.broadcast_to(shape.clone())?.to_vec_i64()?;
        let pairs = a.into_iter().zip(b);
        let dtype = if self.dtype == other.dtype {
            self.dtype
        } else {
            DType::I64
        };
        let values = match op {
            BinaryOp::Eq => pairs.map(|(x, y)| x == y).collect(),
            BinaryOp::Gt => pairs.map(|(x, y)| x > y).collect(),
            BinaryOp::Lt => pairs.map(|(x, y)| x < y).collect(),
            BinaryOp::Ge => pairs.map(|(x, y)| x >= y).collect(),
            BinaryOp::Le => pairs.map(|(x, y)| x <= y).collect(),
            _ => {
                let result = pairs.map(|(x, y)| match op {
                    BinaryOp::Add => x.checked_add(y),
                    BinaryOp::Sub => x.checked_sub(y),
                    BinaryOp::Mul => x.checked_mul(y),
                    BinaryOp::Div => x.checked_div(y),
                    BinaryOp::Pow => x.checked_pow(u32::try_from(y).ok()?),
                    BinaryOp::Max => Some(x.max(y)),
                    BinaryOp::Min => Some(x.min(y)),
                    _ => unreachable!("comparisons handled above"),
                });
                return Self::checked_integers(result, shape, dtype);
            }
        };
        Self::from_vec_bool(values, shape)
    }

    fn binary_op(&self, op: BinaryOp, other: &Tensor) -> Result<Self> {
        self.ensure_same_device(other)?;
        let out_shape = self.shape.broadcast_with(&other.shape)?;

        if self.dtype.is_integer() && other.dtype.is_integer() {
            return self.integer_binary(op, other, out_shape);
        }

        // Fast path: both F32
        if self.dtype == DType::F32 && other.dtype == DType::F32 {
            let backend = backend_for(self.device)?;
            let storage = backend.binary_op(op, &self.view(), &other.view(), &out_shape)?;
            return Ok(Self::from_storage(
                storage,
                out_shape,
                DType::F32,
                self.device,
            ));
        }

        // Native 64-bit precision path when either operand is F64
        if self.dtype == DType::F64 || other.dtype == DType::F64 {
            let a_c = self.broadcast_to(out_shape.clone())?.contiguous()?;
            let b_c = other.broadcast_to(out_shape.clone())?.contiguous()?;
            let av = a_c.to_vec_f64()?;
            let bv = b_c.to_vec_f64()?;
            let out: Vec<f64> = av
                .iter()
                .zip(bv.iter())
                .map(|(&x, &y)| match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    BinaryOp::Pow => x.powf(y),
                    BinaryOp::Max => x.max(y),
                    BinaryOp::Min => x.min(y),
                    BinaryOp::Eq => {
                        if x == y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Gt => {
                        if x > y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Lt => {
                        if x < y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Ge => {
                        if x >= y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Le => {
                        if x <= y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                })
                .collect();
            return Tensor::from_vec_f64(out, out_shape);
        }

        // General multi-dtype path (F16, BF16, I32, I64, U8, Bool): compute in F32 & cast back
        let target_dtype = self.dtype;
        let a_f32 = self.cast(DType::F32);
        let b_f32 = other.cast(DType::F32);
        let backend = backend_for(self.device)?;
        let storage = backend.binary_op(op, &a_f32.view(), &b_f32.view(), &out_shape)?;
        let out_f32 = Self::from_storage(storage, out_shape, DType::F32, self.device);
        let is_cmp = matches!(
            op,
            BinaryOp::Eq | BinaryOp::Gt | BinaryOp::Lt | BinaryOp::Ge | BinaryOp::Le
        );
        if is_cmp {
            Ok(out_f32.cast(DType::Bool))
        } else {
            Ok(out_f32.cast(target_dtype))
        }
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
        if self.dtype.is_integer() && s.fract() == 0.0 {
            let exponent = u32::try_from(s as i64).map_err(|_| {
                TfError::InvalidArgument("integer power requires a nonnegative u32 exponent".into())
            })?;
            let values = self
                .to_vec_i64()?
                .into_iter()
                .map(|x| x.checked_pow(exponent));
            return Self::checked_integers(values, self.shape.clone(), self.dtype);
        }
        self.pow(&Tensor::scalar(s))
    }

    pub fn where_cond(cond: &Tensor, x: &Tensor, y: &Tensor) -> Result<Self> {
        cond.ensure_same_device(x)?;
        cond.ensure_same_device(y)?;
        let out_shape = cond
            .shape
            .broadcast_with(&x.shape)?
            .broadcast_with(&y.shape)?;
        let c_f32 = cond.cast(DType::F32);
        let x_f32 = x.cast(DType::F32);
        let y_f32 = y.cast(DType::F32);
        let backend = backend_for(cond.device)?;
        let storage =
            backend.where_cond(&c_f32.view(), &x_f32.view(), &y_f32.view(), &out_shape)?;
        let out = Self::from_storage(storage, out_shape, DType::F32, x.device);
        Ok(out.cast(x.dtype))
    }

    // ---- Elementwise Unary Operations ----

    fn unary_op(&self, op: UnaryOp) -> Result<Self> {
        if self.dtype.is_integer() {
            let apply: fn(i64) -> Option<i64> = match op {
                UnaryOp::Neg => i64::checked_neg,
                UnaryOp::Abs => i64::checked_abs,
                UnaryOp::Square => |x| x.checked_mul(x),
                _ => return Ok(self.cast(DType::F32).unary_op(op)?.cast(self.dtype)),
            };
            return Self::checked_integers(
                self.to_vec_i64()?.into_iter().map(apply),
                self.shape.clone(),
                self.dtype,
            );
        }
        if self.dtype == DType::F32 {
            let backend = backend_for(self.device)?;
            let storage = backend.unary_op(op, &self.view())?;
            return Ok(Self::from_storage(
                storage,
                self.shape.clone(),
                DType::F32,
                self.device,
            ));
        }
        let a_f32 = self.cast(DType::F32);
        let backend = backend_for(self.device)?;
        let storage = backend.unary_op(op, &a_f32.view())?;
        Ok(
            Self::from_storage(storage, self.shape.clone(), DType::F32, self.device)
                .cast(self.dtype),
        )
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
    /// Stable log(1 + exp(x)) for large positive and negative inputs.
    pub fn softplus(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Softplus)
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
        let a_f32 = self.cast(DType::F32);
        let backend = backend_for(self.device)?;
        let storage = backend.leaky_relu(&a_f32.view(), alpha)?;
        Ok(
            Self::from_storage(storage, self.shape.clone(), DType::F32, self.device)
                .cast(self.dtype),
        )
    }

    pub fn clamp(&self, min: f32, max: f32) -> Result<Self> {
        let a_f32 = self.cast(DType::F32);
        let backend = backend_for(self.device)?;
        let storage = backend.clamp(&a_f32.view(), min, max)?;
        Ok(
            Self::from_storage(storage, self.shape.clone(), DType::F32, self.device)
                .cast(self.dtype),
        )
    }

    // ---- Linear Algebra ----

    /// Matrix multiplication supporting 2D `[M, K] @ [K, N]` and batched N-D `[..., M, K] @ [..., K, N]`.
    pub fn matmul(&self, other: &Tensor) -> Result<Self> {
        self.matmul_on(other, self.device)
    }

    /// Execute a matrix product on the selected backend. Storage remains on the host.
    pub fn matmul_on(&self, other: &Tensor, device: Device) -> Result<Self> {
        if device.is_gpu() && (self.dtype != DType::F32 || other.dtype != DType::F32) {
            return Err(TfError::InvalidArgument(
                "WGPU matmul requires f32 operands".into(),
            ));
        }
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

        let a_f32 = self.cast(DType::F32);
        let b_f32 = other.cast(DType::F32);
        let backend = backend_for(device)?;
        let storage = backend.matmul(&a_f32.view(), &b_f32.view(), &out_shape)?;
        Ok(Self::from_storage(storage, out_shape, DType::F32, self.device).cast(self.dtype))
    }

    // ---- Reductions ----

    fn reduce_impl(&self, op: ReduceOp, axes: Option<&[isize]>, keep_dims: bool) -> Result<Self> {
        let rank = self.rank();
        let norm_axes: Vec<usize> = match axes {
            None => (0..rank).collect(),
            Some(ax_list) => self.shape.normalize_axes(ax_list)?,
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
        let a_f32 = self.cast(DType::F32);
        let backend = backend_for(self.device)?;
        let storage = backend.reduce(op, &a_f32.view(), &norm_axes, &out_shape)?;
        Ok(Self::from_storage(storage, out_shape, DType::F32, self.device).cast(self.dtype))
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
            if tgt_d == 1 && cur_d != 1 {
                axes_to_sum.push(i as isize);
            }
        }
        if !axes_to_sum.is_empty() {
            current = current.sum_axes(&axes_to_sum, true)?;
        }
        Ok(current)
    }

    // ---- Vision / NN Spatial Operations (NHWC like TensorFlow) ----

    pub fn conv2d(&self, kernel: &Tensor, strides: [usize; 2], padding: Padding) -> Result<Self> {
        self.ensure_same_device(kernel)?;
        let backend = backend_for(self.device)?;
        let (storage, out_shape) =
            backend.conv2d_nhwc(&self.view(), &kernel.view(), strides, padding)?;
        Ok(Self::from_storage(
            storage,
            out_shape,
            self.dtype,
            self.device,
        ))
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
