use tf_autograd::TrackedTensor;
use tf_core::Result;

/// Built-in activation functions (mirrors `tf.keras.activations`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    Linear,
    Relu,
    LeakyRelu(f32),
    Sigmoid,
    Tanh,
    Softmax,
    Gelu,
}

impl Activation {
    pub fn apply(&self, x: &TrackedTensor) -> Result<TrackedTensor> {
        match *self {
            Activation::Linear => Ok(x.clone()),
            Activation::Relu => x.relu(),
            Activation::LeakyRelu(alpha) => x.leaky_relu(alpha),
            Activation::Sigmoid => x.sigmoid(),
            Activation::Tanh => x.tanh(),
            Activation::Softmax => x.softmax(-1),
            Activation::Gelu => x.gelu(),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_lowercase().as_str() {
            "linear" | "none" => Some(Activation::Linear),
            "relu" => Some(Activation::Relu),
            "leaky_relu" => Some(Activation::LeakyRelu(0.01)),
            "sigmoid" => Some(Activation::Sigmoid),
            "tanh" => Some(Activation::Tanh),
            "softmax" => Some(Activation::Softmax),
            "gelu" => Some(Activation::Gelu),
            _ => None,
        }
    }
}
