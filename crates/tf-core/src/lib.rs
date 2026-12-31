//! `tf-core`: Core Tensor, Shape, Broadcasting, DType, Device, and extensible Backend engine
//! for `tensorflow-rust`.

pub mod backend;
pub mod device;
pub mod dtype;
pub mod error;
pub mod rng;
pub mod shape;
pub mod tensor;

pub use backend::{Backend, BinaryOp, Padding, ReduceOp, Storage, TensorView, UnaryOp};
pub use device::Device;
pub use dtype::DType;
pub use error::{Result, TfError};
pub use rng::{set_global_seed, Rng};
pub use shape::Shape;
pub use tensor::{Tensor, TensorData};
