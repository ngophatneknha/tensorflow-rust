//! `tf-autograd`: Reverse-mode (`tf.GradientTape`, higher-order, custom gradients, Jacobian)
//! and Forward-mode (`DualTensor` / `forward_jvp`) automatic differentiation.

pub mod forward;
pub mod op;
pub mod tape;
pub mod variable;

pub use forward::{forward_jvp, DualTensor};
pub use op::{BackwardOp, CustomVjpFn, TensorId};
pub use tape::GradientTape;
pub use variable::{TrackedTensor, Variable};
#[cfg(feature = "wgpu")]
mod gpu;
#[cfg(feature = "wgpu")]
pub use gpu::{GpuGradients, GpuTape};
