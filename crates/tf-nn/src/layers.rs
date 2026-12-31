use crate::activations::Activation;
use crate::initializers::Initializer;
use tf_autograd::{TrackedTensor, Variable};
use tf_core::{Padding, Result, Tensor};

/// Base trait for all neural network layers (mirrors `tf.keras.layers.Layer`).
pub trait Layer: Send + Sync {
    fn name(&self) -> &str;
    fn layer_type(&self) -> &'static str;
    fn call(&self, input: &TrackedTensor, training: bool) -> Result<TrackedTensor>;
    fn trainable_variables(&self) -> Vec<Variable>;
    /// Stable inference state, including non-trainable moving statistics.
    fn checkpoint_variables(&self) -> Vec<Variable> {
        self.trainable_variables()
    }
    fn param_count(&self) -> usize {
        self.trainable_variables()
            .iter()
            .map(|v| v.shape().numel())
            .sum()
    }
}

/// Fully-connected layer: `y = activation(x @ W + b)` (mirrors `tf.keras.layers.Dense`).
#[derive(Debug, Clone)]
pub struct Dense {
    name: String,
    pub kernel: Variable,
    pub bias: Option<Variable>,
    pub activation: Activation,
    pub in_features: usize,
    pub out_features: usize,
}

impl Dense {
    pub fn new(in_features: usize, out_features: usize, activation: Activation) -> Self {
        Self::with_options(
            in_features,
            out_features,
            activation,
            true,
            Initializer::GlorotUniform,
            format!("dense_{in_features}x{out_features}"),
        )
    }

    pub fn with_options(
        in_features: usize,
        out_features: usize,
        activation: Activation,
        use_bias: bool,
        kernel_initializer: Initializer,
        name: impl Into<String>,
    ) -> Self {
        let name = name.into();
        let w_init =
            kernel_initializer.init([in_features, out_features], in_features, out_features);
        let kernel = Variable::named(w_init, format!("{name}/kernel"), true);
        let bias = if use_bias {
            Some(Variable::named(
                Tensor::zeros([out_features]),
                format!("{name}/bias"),
                true,
            ))
        } else {
            None
        };
        Self {
            name,
            kernel,
            bias,
            activation,
            in_features,
            out_features,
        }
    }
}

impl Layer for Dense {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "Dense"
    }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        let w = self.kernel.read();
        let mut out = input.matmul(&w)?;
        if let Some(ref b) = self.bias {
            out = out.add(&b.read())?;
        }
        self.activation.apply(&out)
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        let mut vars = vec![self.kernel.clone()];
        if let Some(ref b) = self.bias {
            vars.push(b.clone());
        }
        vars
    }
}

/// 2D Convolution layer in TensorFlow NHWC format (`tf.keras.layers.Conv2D`).
///
/// - Input: `[N, H, W, C_in]`
/// - Kernel: `[K_h, K_w, C_in, C_out]`
#[derive(Debug, Clone)]
pub struct Conv2D {
    name: String,
    pub kernel: Variable,
    pub bias: Option<Variable>,
    pub strides: [usize; 2],
    pub padding: Padding,
    pub activation: Activation,
}

impl Conv2D {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        strides: [usize; 2],
        padding: Padding,
        activation: Activation,
    ) -> Self {
        let name = format!(
            "conv2d_{}x{}_{}to{}",
            kernel_size[0], kernel_size[1], in_channels, out_channels
        );
        let fan_in = kernel_size[0] * kernel_size[1] * in_channels;
        let fan_out = kernel_size[0] * kernel_size[1] * out_channels;
        let k_init = Initializer::GlorotUniform.init(
            [kernel_size[0], kernel_size[1], in_channels, out_channels],
            fan_in,
            fan_out,
        );
        let kernel = Variable::named(k_init, format!("{name}/kernel"), true);
        let bias = Some(Variable::named(
            Tensor::zeros([1, 1, 1, out_channels]),
            format!("{name}/bias"),
            true,
        ));
        Self {
            name,
            kernel,
            bias,
            strides,
            padding,
            activation,
        }
    }
}

impl Layer for Conv2D {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "Conv2D"
    }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        let mut out = input.conv2d(&self.kernel.read(), self.strides, self.padding)?;
        if let Some(ref b) = self.bias {
            out = out.add(&b.read())?;
        }
        self.activation.apply(&out)
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        let mut vars = vec![self.kernel.clone()];
        if let Some(ref b) = self.bias {
            vars.push(b.clone());
        }
        vars
    }
}

/// 2D Max Pooling layer in NHWC format (`tf.keras.layers.MaxPooling2D`).
#[derive(Debug, Clone)]
pub struct MaxPool2D {
    name: String,
    pub pool_size: [usize; 2],
    pub strides: [usize; 2],
    pub padding: Padding,
}

impl MaxPool2D {
    pub fn new(pool_size: [usize; 2], strides: [usize; 2], padding: Padding) -> Self {
        Self {
            name: format!("max_pool2d_{}x{}", pool_size[0], pool_size[1]),
            pool_size,
            strides,
            padding,
        }
    }
}

impl Layer for MaxPool2D {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "MaxPool2D"
    }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        input.max_pool2d(self.pool_size, self.strides, self.padding)
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        Vec::new()
    }
}

/// Flatten all dimensions except batch dimension 0 (`tf.keras.layers.Flatten`).
#[derive(Debug, Clone)]
pub struct Flatten {
    name: String,
}

impl Flatten {
    pub fn new() -> Self {
        Self {
            name: "flatten".into(),
        }
    }
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new()
    }
}

impl Layer for Flatten {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "Flatten"
    }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        let batch = input.dims()[0] as isize;
        input.reshape(&[batch, -1])
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        Vec::new()
    }
}

/// Inverted Dropout regularization (`tf.keras.layers.Dropout`).
#[derive(Debug, Clone)]
pub struct Dropout {
    name: String,
    pub rate: f32,
}

impl Dropout {
    pub fn new(rate: f32) -> Self {
        assert!(
            (0.0..1.0).contains(&rate),
            "Dropout rate must be in [0.0, 1.0)"
        );
        Self {
            name: format!("dropout_{rate}"),
            rate,
        }
    }
}

impl Layer for Dropout {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "Dropout"
    }

    fn call(&self, input: &TrackedTensor, training: bool) -> Result<TrackedTensor> {
        if !training || self.rate == 0.0 {
            return Ok(input.clone());
        }
        let keep_prob = 1.0 - self.rate;
        let scale = 1.0 / keep_prob;
        let rand = Tensor::rand_uniform(input.shape().clone(), 0.0, 1.0);
        let mask = rand.ge(&Tensor::scalar(self.rate))?.mul_scalar(scale)?;
        input.apply_mask(mask)
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        Vec::new()
    }
}

/// Layer Normalization across the last axis (`tf.keras.layers.LayerNormalization`).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    name: String,
    pub gamma: Variable,
    pub beta: Variable,
    pub epsilon: f32,
}

impl LayerNorm {
    pub fn new(features: usize, epsilon: f32) -> Self {
        let name = format!("layer_norm_{features}");
        let gamma = Variable::named(Tensor::ones([features]), format!("{name}/gamma"), true);
        let beta = Variable::named(Tensor::zeros([features]), format!("{name}/beta"), true);
        Self {
            name,
            gamma,
            beta,
            epsilon,
        }
    }
}

impl Layer for LayerNorm {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "LayerNorm"
    }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        let mean = input.mean_axes(&[-1], true)?;
        let centered = input.sub(&mean)?;
        let var = centered.square()?.mean_axes(&[-1], true)?;
        let std = var.add_scalar(self.epsilon)?.sqrt()?;
        let norm = centered.div(&std)?;
        norm.mul(&self.gamma.read())?.add(&self.beta.read())
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}

/// Standalone Activation layer (`tf.keras.layers.Activation`).
#[derive(Debug, Clone)]
pub struct ActivationLayer {
    name: String,
    pub activation: Activation,
}

impl ActivationLayer {
    pub fn new(activation: Activation) -> Self {
        Self {
            name: format!("activation_{activation:?}").to_lowercase(),
            activation,
        }
    }
}

impl Layer for ActivationLayer {
    fn name(&self) -> &str {
        &self.name
    }

    fn layer_type(&self) -> &'static str {
        "Activation"
    }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        self.activation.apply(input)
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        Vec::new()
    }
}
