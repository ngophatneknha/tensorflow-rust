//! # `tf-rs` (`tensorflow-rust`)
//!
//! Machine learning and deep learning on CPU in native Rust.
//! - [`ml`]: tabular datasets, preprocessing, model selection, classification, regression and clustering
//! - [`tf_core`]: Multi-DType `Tensor`, `BFCAllocator`, Copy-on-Write storage, fancy slicing, `einsum`, broadcasting, extensible `Backend` trait + multi-threaded CPU kernels
//! - [`tf_autograd`]: Higher-order `GradientTape`, `Variable`, `custom_gradient`, `jacobian`, and forward-mode `DualTensor` / `forward_jvp`
//! - [`tf_nn`] (re-exported as [`keras`]): recurrent layers, Transformer stacks, attention, CNNs, normalization, sequential and functional models, losses, optimizers and validation-based training.
//! - [`tf_graph`] (re-exported as [`graph`]): Static Computational Graph IR with constant folding and dead-code elimination

//!
//! # Differentiate a scalar
//!
//! ```
//! use tf_rs::{GradientTape, Tensor, Variable};
//! # fn main() -> tf_rs::Result<()> {
//! let x = Variable::new(Tensor::scalar(3.0));
//! let tape = GradientTape::new();
//! let v = x.read();
//! let y = v.square()?.add(&v.mul_scalar(2.0)?)?.add_scalar(1.0)?;
//! let dx = tape.gradient_one(&y, x.id())?.expect("x is connected");
//! assert_eq!(dx.to_scalar()?, 8.0);
//! # Ok(())
//! # }
//! ```

pub use tf_ml as ml;

pub use tf_autograd::{
    forward_jvp, CustomVjpFn, DualTensor, GradientTape, TensorId, TrackedTensor, Variable,
};
pub use tf_core::{
    set_global_seed, AllocatorStats, BFCAllocator, Backend, DType, Device, Padding, Result, Shape,
    SliceArg, Tensor, TfError,
};

pub mod keras {
    pub use tf_nn::*;
}

pub mod graph {
    pub use tf_graph::*;
}

pub mod autodiff {
    pub use tf_autograd::{forward_jvp, CustomVjpFn, DualTensor, GradientTape};
}

pub mod random {
    pub use tf_core::set_global_seed as set_seed;
}

/// Create a constant tracked tensor (`tf.constant`).
pub fn constant(tensor: Tensor) -> TrackedTensor {
    TrackedTensor::constant(tensor)
}

pub use tf_core::{flash_attention, flash_attention_backward, simd_lanes};
#[cfg(feature = "wgpu")]
pub use tf_core::{gpu_adapters, GpuInfo};

#[cfg(feature = "wgpu")]
pub use tf_autograd::{GpuGradients, GpuTape};
#[cfg(feature = "wgpu")]
pub use tf_core::{
    GpuIds, GpuKvCache, GpuMatrix, GpuPrecision, GpuQuantizedMatrix, GpuSampler, GpuSession,
    GpuStats, GpuTensor, PoolStats, Quantization, UpdateRule,
};
#[cfg(feature = "wgpu")]
pub use tf_nn::GpuOptimizer;
