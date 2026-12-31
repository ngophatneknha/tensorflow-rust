pub mod cpu;
pub(crate) mod gemm;
#[cfg(feature = "wgpu")]
pub mod gpu;

use crate::allocator::PooledF32;
use crate::device::Device;
use crate::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, DType};
use crate::error::{Result, TfError};
use crate::shape::Shape;
use std::sync::{Arc, OnceLock};

/// Typed CPU memory buffer supporting all 8 DTypes with `BFCAllocator`-pooled `F32`
/// and Copy-on-Write (`Arc::make_mut`) support.
#[derive(Debug, Clone)]
pub enum CpuBuffer {
    F16(Arc<Vec<u16>>),
    BF16(Arc<Vec<u16>>),
    F32(Arc<PooledF32>),
    F64(Arc<Vec<f64>>),
    I32(Arc<Vec<i32>>),
    I64(Arc<Vec<i64>>),
    U8(Arc<Vec<u8>>),
    Bool(Arc<Vec<bool>>),
}

/// Raw tensor buffer storage.
///
/// CPU storage uses typed buffers (`CpuBuffer`), while `F32` allocations flow
/// through `BFCAllocator` for memory reuse. Future GPU backends extend this enum.
#[derive(Debug, Clone)]
pub enum Storage {
    Cpu(CpuBuffer),
}

impl Storage {
    pub fn from_vec(data: Vec<f32>) -> Self {
        Storage::Cpu(CpuBuffer::F32(Arc::new(PooledF32::from_vec(data))))
    }

    pub fn from_pooled_f32(buf: PooledF32) -> Self {
        Storage::Cpu(CpuBuffer::F32(Arc::new(buf)))
    }

    pub fn from_f64(data: Vec<f64>) -> Self {
        Storage::Cpu(CpuBuffer::F64(Arc::new(data)))
    }

    pub fn from_i32(data: Vec<i32>) -> Self {
        Storage::Cpu(CpuBuffer::I32(Arc::new(data)))
    }

    pub fn from_i64(data: Vec<i64>) -> Self {
        Storage::Cpu(CpuBuffer::I64(Arc::new(data)))
    }

    pub fn from_u8(data: Vec<u8>) -> Self {
        Storage::Cpu(CpuBuffer::U8(Arc::new(data)))
    }

    pub fn from_bool(data: Vec<bool>) -> Self {
        Storage::Cpu(CpuBuffer::Bool(Arc::new(data)))
    }

    pub fn from_f16_bits(data: Vec<u16>) -> Self {
        Storage::Cpu(CpuBuffer::F16(Arc::new(data)))
    }

    pub fn from_bf16_bits(data: Vec<u16>) -> Self {
        Storage::Cpu(CpuBuffer::BF16(Arc::new(data)))
    }

    pub fn dtype(&self) -> DType {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(_) => DType::F16,
                CpuBuffer::BF16(_) => DType::BF16,
                CpuBuffer::F32(_) => DType::F32,
                CpuBuffer::F64(_) => DType::F64,
                CpuBuffer::I32(_) => DType::I32,
                CpuBuffer::I64(_) => DType::I64,
                CpuBuffer::U8(_) => DType::U8,
                CpuBuffer::Bool(_) => DType::Bool,
            },
        }
    }

    pub fn ref_count(&self) -> usize {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(a) => Arc::strong_count(a),
                CpuBuffer::BF16(a) => Arc::strong_count(a),
                CpuBuffer::F32(a) => Arc::strong_count(a),
                CpuBuffer::F64(a) => Arc::strong_count(a),
                CpuBuffer::I32(a) => Arc::strong_count(a),
                CpuBuffer::I64(a) => Arc::strong_count(a),
                CpuBuffer::U8(a) => Arc::strong_count(a),
                CpuBuffer::Bool(a) => Arc::strong_count(a),
            },
        }
    }

    pub fn cpu_buffer(&self) -> Result<&CpuBuffer> {
        match self {
            Storage::Cpu(b) => Ok(b),
        }
    }

    pub fn cpu_slice(&self) -> Result<&[f32]> {
        match self {
            Storage::Cpu(CpuBuffer::F32(v)) => Ok(v.as_slice()),
            other => Err(TfError::DTypeMismatch {
                expected: DType::F32,
                actual: other.dtype(),
            }),
        }
    }

    /// Copy-on-Write mutable access to `F32` storage.
    ///
    /// If `Arc::strong_count == 1`, mutates in place with ZERO allocation;
    /// otherwise clones through `BFCAllocator`.
    pub fn make_mut_f32(&mut self) -> Result<&mut [f32]> {
        match self {
            Storage::Cpu(CpuBuffer::F32(arc)) => Ok(Arc::make_mut(arc).as_mut_slice()),
            other => Err(TfError::DTypeMismatch {
                expected: DType::F32,
                actual: other.dtype(),
            }),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(v) => v.len(),
                CpuBuffer::BF16(v) => v.len(),
                CpuBuffer::F32(v) => v.len(),
                CpuBuffer::F64(v) => v.len(),
                CpuBuffer::I32(v) => v.len(),
                CpuBuffer::I64(v) => v.len(),
                CpuBuffer::U8(v) => v.len(),
                CpuBuffer::Bool(v) => v.len(),
            },
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read element at physical buffer index as `f64`.
    #[inline]
    pub fn get_f64(&self, idx: usize) -> f64 {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(v) => f16_to_f32(v[idx]) as f64,
                CpuBuffer::BF16(v) => bf16_to_f32(v[idx]) as f64,
                CpuBuffer::F32(v) => v[idx] as f64,
                CpuBuffer::F64(v) => v[idx],
                CpuBuffer::I32(v) => v[idx] as f64,
                CpuBuffer::I64(v) => v[idx] as f64,
                CpuBuffer::U8(v) => v[idx] as f64,
                CpuBuffer::Bool(v) => {
                    if v[idx] {
                        1.0
                    } else {
                        0.0
                    }
                }
            },
        }
    }

    /// Convert entire storage buffer to `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(v) => v.iter().map(|&x| f16_to_f32(x)).collect(),
                CpuBuffer::BF16(v) => v.iter().map(|&x| bf16_to_f32(x)).collect(),
                CpuBuffer::F32(v) => v.as_slice().to_vec(),
                CpuBuffer::F64(v) => v.iter().map(|&x| x as f32).collect(),
                CpuBuffer::I32(v) => v.iter().map(|&x| x as f32).collect(),
                CpuBuffer::I64(v) => v.iter().map(|&x| x as f32).collect(),
                CpuBuffer::U8(v) => v.iter().map(|&x| x as f32).collect(),
                CpuBuffer::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
            },
        }
    }

    /// Convert entire storage buffer to `Vec<f64>`.
    pub fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(v) => v.iter().map(|&x| f16_to_f32(x) as f64).collect(),
                CpuBuffer::BF16(v) => v.iter().map(|&x| bf16_to_f32(x) as f64).collect(),
                CpuBuffer::F32(v) => v.iter().map(|&x| x as f64).collect(),
                CpuBuffer::F64(v) => v.as_slice().to_vec(),
                CpuBuffer::I32(v) => v.iter().map(|&x| x as f64).collect(),
                CpuBuffer::I64(v) => v.iter().map(|&x| x as f64).collect(),
                CpuBuffer::U8(v) => v.iter().map(|&x| x as f64).collect(),
                CpuBuffer::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
            },
        }
    }

    /// Cast storage buffer to `target` dtype.
    pub fn cast(&self, target: DType) -> Storage {
        if self.dtype() == target {
            return self.clone();
        }
        match target {
            DType::F32 => Storage::from_vec(self.to_f32_vec()),
            DType::F64 => Storage::from_f64(self.to_f64_vec()),
            DType::F16 => {
                Storage::from_f16_bits(self.to_f32_vec().into_iter().map(f32_to_f16).collect())
            }
            DType::BF16 => {
                Storage::from_bf16_bits(self.to_f32_vec().into_iter().map(f32_to_bf16).collect())
            }
            DType::I32 => {
                Storage::from_i32(self.to_f64_vec().into_iter().map(|x| x as i32).collect())
            }
            DType::I64 => {
                Storage::from_i64(self.to_f64_vec().into_iter().map(|x| x as i64).collect())
            }
            DType::U8 => Storage::from_u8(self.to_f64_vec().into_iter().map(|x| x as u8).collect()),
            DType::Bool => {
                Storage::from_bool(self.to_f64_vec().into_iter().map(|x| x != 0.0).collect())
            }
        }
    }

    /// Gather elements by physical buffer indices while preserving exact `DType`.
    pub fn gather_indices(&self, indices: &[usize]) -> Storage {
        match self {
            Storage::Cpu(b) => match b {
                CpuBuffer::F16(v) => {
                    Storage::from_f16_bits(indices.iter().map(|&i| v[i]).collect())
                }
                CpuBuffer::BF16(v) => {
                    Storage::from_bf16_bits(indices.iter().map(|&i| v[i]).collect())
                }
                CpuBuffer::F32(v) => {
                    let mut dst = PooledF32::zeros(indices.len());
                    for (slot, &i) in dst.as_mut_slice().iter_mut().zip(indices.iter()) {
                        *slot = v[i];
                    }
                    Storage::from_pooled_f32(dst)
                }
                CpuBuffer::F64(v) => Storage::from_f64(indices.iter().map(|&i| v[i]).collect()),
                CpuBuffer::I32(v) => Storage::from_i32(indices.iter().map(|&i| v[i]).collect()),
                CpuBuffer::I64(v) => Storage::from_i64(indices.iter().map(|&i| v[i]).collect()),
                CpuBuffer::U8(v) => Storage::from_u8(indices.iter().map(|&i| v[i]).collect()),
                CpuBuffer::Bool(v) => Storage::from_bool(indices.iter().map(|&i| v[i]).collect()),
            },
        }
    }
}

/// Lightweight borrowed view passed to backend kernels.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub storage: &'a Storage,
    pub shape: &'a Shape,
    pub strides: &'a [usize],
    pub offset: usize,
}

impl<'a> TensorView<'a> {
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.offset == 0 && self.shape.is_contiguous(self.strides)
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
    Eq,
    Gt,
    Lt,
    Ge,
    Le,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    Softplus,
    Relu,
    Square,
    Recip,
    Gelu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// TensorFlow-compatible padding mode for convolution and pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Padding {
    Valid,
    Same,
}

/// Extensible hardware compute backend trait.
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn device(&self) -> Device;

    fn contiguous(&self, view: &TensorView<'_>) -> Result<Storage>;

    fn binary_op(
        &self,
        op: BinaryOp,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage>;

    fn unary_op(&self, op: UnaryOp, a: &TensorView<'_>) -> Result<Storage>;

    fn leaky_relu(&self, a: &TensorView<'_>, alpha: f32) -> Result<Storage>;

    fn clamp(&self, a: &TensorView<'_>, min: f32, max: f32) -> Result<Storage>;

    fn where_cond(
        &self,
        cond: &TensorView<'_>,
        x: &TensorView<'_>,
        y: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage>;

    fn matmul(&self, a: &TensorView<'_>, b: &TensorView<'_>, out_shape: &Shape) -> Result<Storage>;

    fn reduce(
        &self,
        op: ReduceOp,
        a: &TensorView<'_>,
        axes: &[usize],
        out_shape: &Shape,
    ) -> Result<Storage>;

    fn argmax(&self, a: &TensorView<'_>, axis: usize) -> Result<(Vec<usize>, Shape)>;

    fn conv2d_nhwc(
        &self,
        input: &TensorView<'_>,
        kernel: &TensorView<'_>,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Storage, Shape)>;

    fn conv2d_nhwc_backward_input(
        &self,
        grad_out: &TensorView<'_>,
        kernel: &TensorView<'_>,
        input_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Storage>;

    fn conv2d_nhwc_backward_kernel(
        &self,
        input: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        kernel_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Storage>;

    fn max_pool2d_nhwc(
        &self,
        input: &TensorView<'_>,
        pool_size: [usize; 2],
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Storage, Shape, Vec<usize>)>;

    fn max_pool2d_nhwc_backward(
        &self,
        grad_out: &TensorView<'_>,
        argmax_indices: &[usize],
        input_shape: &Shape,
    ) -> Result<Storage>;
}

static CPU_BACKEND: OnceLock<cpu::CpuBackend> = OnceLock::new();

pub fn backend_for(device: Device) -> Result<&'static dyn Backend> {
    match device {
        Device::Cpu => Ok(CPU_BACKEND.get_or_init(cpu::CpuBackend::new)),
        #[cfg(feature = "wgpu")]
        Device::Gpu(i) => Ok(gpu::get(i)?),
        #[cfg(not(feature = "wgpu"))]
        other => Err(TfError::UnsupportedDevice(other)),
    }
}
