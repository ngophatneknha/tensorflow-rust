//! `tf-nn`: Keras-like Neural Network API (`tf.keras`) for `tensorflow-rust`.

pub mod activations;
pub mod data;
pub mod initializers;
pub mod layers;
pub mod losses;
pub mod model;
pub mod optimizers;

pub use activations::Activation;
pub use data::Dataset;
pub use initializers::Initializer;
pub use layers::{ActivationLayer, Conv2D, Dense, Dropout, Flatten, Layer, LayerNorm, MaxPool2D};
pub use losses::{
    BinaryCrossentropy, CategoricalCrossentropy, Loss, MeanSquaredError,
    SparseCategoricalCrossentropy,
};
pub use model::{Checkpoint, History, Sequential};
pub use optimizers::{Adam, Optimizer, RMSprop, SGD};
