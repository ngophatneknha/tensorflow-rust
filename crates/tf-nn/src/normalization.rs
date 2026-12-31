use crate::{sequence::*, Activation, Conv2D, Layer};
use std::sync::{Arc, Mutex};
use tf_autograd::{TrackedTensor as T, Variable};
use tf_core::{DType, Padding, Result, Tensor};

/// Channel-last normalization. Training uses population variance and updates
/// moving statistics as momentum * previous + (1 - momentum) * batch.
#[derive(Clone, Debug)]
pub struct BatchNorm {
    width: usize,
    momentum: f32,
    epsilon: f32,
    gamma: Variable,
    beta: Variable,
    mean: Variable,
    variance: Variable,
    stats_lock: Arc<Mutex<()>>,
}
impl BatchNorm {
    pub fn new(width: usize, momentum: f32, epsilon: f32) -> Result<Self> {
        matrix(1, width)?;
        if !(0.0..1.).contains(&momentum) || !epsilon.is_finite() || epsilon <= 0. {
            return Err(invalid(
                "expected momentum in [0,1) and positive finite epsilon",
            ));
        }
        let state = |name, value, trainable| {
            Variable::named(
                Tensor::full([width], value),
                format!("batch_norm_{width}/{name}"),
                trainable,
            )
        };
        Ok(Self {
            width,
            momentum,
            epsilon,
            gamma: state("gamma", 1., true),
            beta: state("beta", 0., true),
            mean: state("moving_mean", 0., false),
            variance: state("moving_variance", 1., false),
            stats_lock: Arc::new(Mutex::new(())),
        })
    }
}
impl Layer for BatchNorm {
    fn name(&self) -> &str {
        "batch_norm"
    }
    fn layer_type(&self) -> &'static str {
        "BatchNorm"
    }
    fn call(&self, x: &T, training: bool) -> Result<T> {
        if x.rank() < 2
            || x.dims().contains(&0)
            || x.dims().last() != Some(&self.width)
            || x.dtype() != DType::F32
        {
            return Err(invalid(
                "expected nonempty channel-last f32 tensor with batch dimension",
            ));
        }
        let lock = || {
            self.stats_lock
                .lock()
                .map_err(|_| invalid("batch statistics lock poisoned"))
        };
        let (centered, var) = if training {
            let axes = (0..x.rank() as isize - 1).collect::<Vec<_>>();
            let mean = x.mean_axes(&axes, false)?;
            let centered = x.sub(&mean)?;
            let var = centered.square()?.mean_axes(&axes, false)?;
            let _guard = lock()?;
            let update = |v: &Variable, batch: &T| {
                v.value()
                    .mul_scalar(self.momentum)?
                    .add(&batch.tensor().mul_scalar(1. - self.momentum)?)
            };
            let new_mean = update(&self.mean, &mean)?;
            let new_var = update(&self.variance, &var)?;
            if new_mean
                .to_vec()?
                .iter()
                .chain(&new_var.to_vec()?)
                .any(|v| !v.is_finite())
            {
                return Err(invalid("non-finite batch statistics"));
            }
            self.mean.assign(new_mean);
            self.variance.assign(new_var);
            (centered, var)
        } else {
            let _guard = lock()?;
            (x.sub(&self.mean.read())?, self.variance.read())
        };
        centered
            .div(&var.add_scalar(self.epsilon)?.sqrt()?)?
            .mul(&self.gamma.read())?
            .add(&self.beta.read())
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
    fn checkpoint_variables(&self) -> Vec<Variable> {
        vec![
            self.gamma.clone(),
            self.beta.clone(),
            self.mean.clone(),
            self.variance.clone(),
        ]
    }
}

/// Average over the two spatial dimensions of NHWC feature maps.
#[derive(Debug, Copy, Clone, Default)]
pub struct GlobalAveragePool2D;
impl Layer for GlobalAveragePool2D {
    fn name(&self) -> &str {
        "global_average_pool_2d"
    }
    fn layer_type(&self) -> &'static str {
        "GlobalAveragePool2D"
    }
    fn call(&self, x: &T, _training: bool) -> Result<T> {
        if x.rank() != 4 || x.dims().contains(&0) || x.dtype() != DType::F32 {
            return Err(invalid("expected nonempty f32 NHWC input"));
        }
        x.mean_axes(&[1, 2], false)
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        vec![]
    }
}

/// Two 3x3 convolutions with normalization and an identity skip.
#[derive(Debug, Clone)]
pub struct ResidualConv2D {
    conv1: Conv2D,
    bn1: BatchNorm,
    conv2: Conv2D,
    bn2: BatchNorm,
}
impl ResidualConv2D {
    pub fn new(channels: usize) -> Result<Self> {
        matrix(channels.saturating_mul(9), channels)?;
        let conv = || {
            let mut layer = Conv2D::new(
                channels,
                channels,
                [3, 3],
                [1, 1],
                Padding::Same,
                Activation::Linear,
            );
            layer.bias = None;
            layer
        };
        Ok(Self {
            conv1: conv(),
            bn1: BatchNorm::new(channels, 0.9, 1e-5)?,
            conv2: conv(),
            bn2: BatchNorm::new(channels, 0.9, 1e-5)?,
        })
    }
}
impl Layer for ResidualConv2D {
    fn name(&self) -> &str {
        "residual_conv2d"
    }
    fn layer_type(&self) -> &'static str {
        "ResidualConv2D"
    }
    fn call(&self, x: &T, training: bool) -> Result<T> {
        if x.rank() != 4
            || x.dims().contains(&0)
            || x.dims()[3] != self.bn1.width
            || x.dtype() != DType::F32
        {
            return Err(invalid("expected nonempty matching f32 NHWC input"));
        }
        let y = self
            .bn1
            .call(&self.conv1.call(x, training)?, training)?
            .relu()?;
        let z = self.bn2.call(&self.conv2.call(&y, training)?, training)?;
        x.add(&z)?.relu()
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        self.checkpoint_variables()
            .into_iter()
            .filter(Variable::is_trainable)
            .collect()
    }
    fn checkpoint_variables(&self) -> Vec<Variable> {
        let parts: [&dyn Layer; 4] = [&self.conv1, &self.bn1, &self.conv2, &self.bn2];
        parts
            .into_iter()
            .flat_map(Layer::checkpoint_variables)
            .collect()
    }
}
