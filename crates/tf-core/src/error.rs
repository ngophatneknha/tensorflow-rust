use crate::device::Device;
use crate::dtype::DType;
use thiserror::Error;

/// Unified error type for all tensor, autograd, graph, and NN operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum TfError {
    #[error("Shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("Cannot broadcast shapes {lhs:?} and {rhs:?}")]
    BroadcastError { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("Invalid shape {shape:?}: {reason}")]
    InvalidShape { shape: Vec<usize>, reason: String },

    #[error("Invalid axis {axis} for tensor with rank {rank}")]
    InvalidAxis { axis: isize, rank: usize },

    #[error("Invalid reshape: cannot reshape tensor of {numel} elements into {target:?}")]
    InvalidReshape { numel: usize, target: Vec<isize> },

    #[error("MatMul dimension mismatch: lhs {lhs:?} cannot be multiplied with rhs {rhs:?}")]
    MatMulError { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("DType mismatch: expected {expected}, got {actual}")]
    DTypeMismatch { expected: DType, actual: DType },

    #[error("Device mismatch: {lhs} vs {rhs}")]
    DeviceMismatch { lhs: Device, rhs: Device },

    #[error("Unsupported device: {0} (backend not registered yet)")]
    UnsupportedDevice(Device),

    #[error("Index out of bounds: index {index} for dimension size {dim}")]
    IndexOutOfBounds { index: usize, dim: usize },

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("Autograd error: {0}")]
    AutogradError(String),

    #[error("Graph error: {0}")]
    GraphError(String),

    #[error("Serialization error: {0}")]
    SerializationError(String),
}

pub type Result<T> = std::result::Result<T, TfError>;
