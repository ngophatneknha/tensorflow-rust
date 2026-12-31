//! `tf-autograd`: Reverse-mode automatic differentiation (`tf.GradientTape` & `tf.Variable`).

pub mod op;
pub mod tape;
pub mod variable;

pub use op::{BackwardOp, TensorId};
pub use tape::GradientTape;
pub use variable::{TrackedTensor, Variable};
