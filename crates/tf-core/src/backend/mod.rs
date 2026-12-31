pub mod cpu;

use crate::device::Device;
use crate::error::{Result, TfError};
use crate::shape::Shape;
use std::sync::{Arc, OnceLock};

/// Raw tensor buffer storage.
///
/// Phase 1 stores contiguous `f32` slices in CPU memory; future GPU backends
/// (wgpu / CUDA) will extend this enum with device-resident buffer handles.
#[derive(Debug, Clone)]
pub enum Storage {
    Cpu(Arc<Vec<f32>>),
}

impl Storage {
    pub fn from_vec(data: Vec<f32>) -> Self {
        Storage::Cpu(Arc::new(data))
    }

    pub fn cpu_slice(&self) -> Result<&[f32]> {
        match self {
            Storage::Cpu(v) => Ok(v.as_slice()),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Storage::Cpu(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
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
///
/// Implementing this trait allows plugging in new accelerators (e.g. wgpu,
/// CUDA, Metal, ROCm) without changing higher-level autograd, graph, or Keras code.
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

    fn matmul(
        &self,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage>;

    fn reduce(
        &self,
        op: ReduceOp,
        a: &TensorView<'_>,
        axes: &[usize],
        out_shape: &Shape,
    ) -> Result<Storage>;

    fn argmax(&self, a: &TensorView<'_>, axis: usize) -> Result<(Vec<usize>, Shape)>;

    /// NHWC 2D Convolution:
    /// - `input`: `[N, H, W, C_in]`
    /// - `kernel`: `[K_h, K_w, C_in, C_out]` (TensorFlow standard layout)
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

    /// NHWC 2D Max Pooling returning `(output_storage, output_shape, flat_argmax_indices)`.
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

/// Look up the registered backend implementation for `device`.
pub fn backend_for(device: Device) -> Result<&'static dyn Backend> {
    match device {
        Device::Cpu => Ok(CPU_BACKEND.get_or_init(cpu::CpuBackend::new)),
        other => Err(TfError::UnsupportedDevice(other)),
    }
}
