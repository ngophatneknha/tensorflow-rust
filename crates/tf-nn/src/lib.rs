//! `tf-nn`: Keras-like Neural Network API (`tf.keras`) for `tensorflow-rust`.

pub mod activations;
mod attention;
mod bpe;
mod decoder;
pub use decoder::{DecoderConfig, DecoderOnlyTransformer};
mod embedding;
mod generation;
mod language;
pub use bpe::BpeTokenizer;
pub use embedding::Embedding;
pub use generation::Sampling;
pub use language::{LanguageStep, LanguageTrainer, TokenBatch};
mod recurrent;
mod sequence;
mod transformer;
mod wordpiece;
pub use attention::MultiHeadAttention;
pub use recurrent::{Gru, GruOutput, Lstm, LstmOutput};
pub use transformer::{sinusoidal_positions, Transformer, TransformerConfig, TransformerEncoder};
pub use wordpiece::WordPieceTokenizer;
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
    SparseCategoricalCrossentropy, TokenCrossEntropy,
};
pub use model::{Checkpoint, FitOptions, History, Model, Sequential};
pub use optimizers::{Adam, Optimizer, RMSprop, SGD};
pub use tensorboard::SummaryWriter;
#[cfg(feature = "wgpu")]
mod gpu_optimizer;
#[cfg(feature = "wgpu")]
pub use gpu_optimizer::GpuOptimizer;
#[cfg(feature = "wgpu")]
mod gpu_transformer;
#[cfg(feature = "wgpu")]
pub use gpu_transformer::{GpuDecodeState, GpuDecoder, GpuLanguageTrainer, GpuTokenBatch};
