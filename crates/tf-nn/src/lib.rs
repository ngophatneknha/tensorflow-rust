//! `tf-nn`: Keras-like Neural Network API (`tf.keras`) for `tensorflow-rust`.

pub mod activations;
mod attention;
mod recurrent;
mod sequence;
mod transformer;
pub use attention::MultiHeadAttention;
pub use recurrent::{Gru, GruOutput, Lstm, LstmOutput};
pub use transformer::{sinusoidal_positions, Transformer, TransformerConfig, TransformerEncoder};
pub mod data;
pub mod functional;
pub mod initializers;
pub mod layers;
pub mod losses;
pub mod model;
mod normalization;
pub mod optimizers;
mod training;
pub use normalization::{BatchNorm, GlobalAveragePool2D, ResidualConv2D};
pub use training::{AdamW, EarlyStopping, Scheduled, ValidationHistory};
pub mod tensorboard;

pub use activations::Activation;
pub use data::Dataset;
pub use functional::{FunctionalModel, SymbolicNode};
pub use initializers::Initializer;
pub use layers::{ActivationLayer, Conv2D, Dense, Dropout, Flatten, Layer, LayerNorm, MaxPool2D};
pub use losses::{
    BinaryCrossentropy, CategoricalCrossentropy, Loss, MeanSquaredError,
    SparseCategoricalCrossentropy,
};
pub use model::{Checkpoint, FitOptions, History, Model, Sequential};
pub use optimizers::{Adam, Optimizer, RMSprop, SGD};
pub use tensorboard::SummaryWriter;
