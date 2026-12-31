use tf_core::{Shape, Tensor};

/// Parameter initialization strategies (mirrors `tf.keras.initializers`).
#[derive(Debug, Clone, Copy)]
pub enum Initializer {
    Zeros,
    Ones,
    Constant(f32),
    RandomNormal {
        mean: f32,
        std: f32,
    },
    RandomUniform {
        low: f32,
        high: f32,
    },
    /// Xavier / Glorot uniform: `U(-sqrt(6 / (fan_in + fan_out)), +sqrt(6 / (fan_in + fan_out)))`.
    GlorotUniform,
    /// Kaiming / He normal: `N(0, sqrt(2 / fan_in))`.
    HeNormal,
}

impl Initializer {
    pub fn init(&self, shape: impl Into<Shape>, fan_in: usize, fan_out: usize) -> Tensor {
        let shape = shape.into();
        match *self {
            Initializer::Zeros => Tensor::zeros(shape),
            Initializer::Ones => Tensor::ones(shape),
            Initializer::Constant(v) => Tensor::full(shape, v),
            Initializer::RandomNormal { mean, std } => Tensor::rand_normal(shape, mean, std),
            Initializer::RandomUniform { low, high } => Tensor::rand_uniform(shape, low, high),
            Initializer::GlorotUniform => {
                let limit = (6.0f32 / ((fan_in + fan_out).max(1) as f32)).sqrt();
                Tensor::rand_uniform(shape, -limit, limit)
            }
            Initializer::HeNormal => {
                let std = (2.0f32 / (fan_in.max(1) as f32)).sqrt();
                Tensor::rand_normal(shape, 0.0, std)
            }
        }
    }
}
