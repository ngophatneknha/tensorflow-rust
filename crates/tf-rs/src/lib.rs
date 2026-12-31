//! # `tf-rs` (`tensorflow-rust`)
//!
//! A pure-Rust reimplementation of TensorFlow's core architecture:
//! - [`tf_core`]: Multi-DType `Tensor`, `BFCAllocator`, Copy-on-Write storage, fancy slicing, `einsum`, broadcasting, extensible `Backend` trait + multi-threaded CPU kernels
//! - [`tf_autograd`]: Higher-order `GradientTape`, `Variable`, `custom_gradient`, `jacobian`, and forward-mode `DualTensor` / `forward_jvp`
//! - [`tf_nn`] (re-exported as [`keras`]): `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `LayerNorm`, `Sequential`, losses, and `SGD`/`Adam`/`RMSprop` optimizers
//! - [`tf_graph`] (re-exported as [`graph`]): Static Computational Graph IR with constant folding and dead-code elimination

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
