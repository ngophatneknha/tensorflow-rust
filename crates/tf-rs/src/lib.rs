//! # `tf-rs` (`tensorflow-rust`)
//!
//! A pure-Rust reimplementation of TensorFlow's core architecture:
//! - [`tf_core`]: N-dimensional `Tensor`, broadcasting, zero-copy views, extensible `Backend` trait + multi-threaded CPU kernels
//! - [`tf_autograd`]: `GradientTape`, `Variable`, and reverse-mode automatic differentiation
//! - [`tf_nn`] (re-exported as [`keras`]): `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `LayerNorm`, `Sequential`, losses, and `SGD`/`Adam`/`RMSprop` optimizers
//! - [`tf_graph`] (re-exported as [`graph`]): Static Computational Graph IR with constant folding and dead-code elimination

pub use tf_autograd::{GradientTape, TensorId, TrackedTensor, Variable};
pub use tf_core::{set_global_seed, Backend, DType, Device, Padding, Result, Shape, Tensor, TfError};

pub mod keras {
    pub use tf_nn::*;
}

pub mod graph {
    pub use tf_graph::*;
}

pub mod random {
    pub use tf_core::set_global_seed as set_seed;
}

/// Create a constant tracked tensor (mirrors `tf.constant`).
pub fn constant(tensor: Tensor) -> TrackedTensor {
    TrackedTensor::constant(tensor)
}
