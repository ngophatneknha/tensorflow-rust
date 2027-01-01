//! `tf-core`: Core Multi-DType Tensor, BFCAllocator, Copy-on-Write Storage, Fancy Slicing,
//! Einstein Summation (`einsum`), Shape/Broadcasting, and extensible Backend engine.

pub mod allocator;
pub mod backend;
pub mod checkpoint;
pub mod device;
pub mod dtype;
pub mod einsum;
pub mod error;
pub mod indexing;
pub mod rng;
pub mod shape;
pub mod tensor;

pub use allocator::{AllocatorStats, BFCAllocator, PooledF32};
pub use backend::gemm::simd_lanes;
#[cfg(feature = "wgpu")]
pub use backend::gpu::{gpu_adapters, GpuInfo};
pub use backend::{Backend, BinaryOp, CpuBuffer, Padding, ReduceOp, Storage, TensorView, UnaryOp};
pub use device::Device;
pub use dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, DType};
pub use error::{Result, TfError};
pub use indexing::SliceArg;
pub use rng::{set_global_seed, Rng};
pub use shape::Shape;
pub use tensor::{Tensor, TensorData};
mod flash;
pub use flash::{flash_attention, flash_attention_backward};

#[cfg(feature = "wgpu")]
pub use backend::gpu::{
    GpuIds, GpuKvCache, GpuMatrix, GpuPrecision, GpuQuantizedMatrix, GpuSampler, GpuSession,
    GpuStats, GpuTensor, PoolStats, Quantization, UpdateRule,
};
