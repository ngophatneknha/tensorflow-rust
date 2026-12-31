use std::collections::HashMap;
use tf_autograd::{TensorId, Variable};
use tf_core::{Result, Tensor};

/// Optimizer trait (mirrors `tf.keras.optimizers.Optimizer`).
pub trait Optimizer: Send + Sync {
    fn name(&self) -> &'static str;
    fn learning_rate(&self) -> f32;
    fn set_learning_rate(&mut self, lr: f32);
    fn apply_gradients(&mut self, grads_and_vars: &[(Option<Tensor>, Variable)]) -> Result<()>;
}

/// Stochastic Gradient Descent with optional Momentum and Weight Decay (`tf.keras.optimizers.SGD`).
#[derive(Debug, Clone)]
pub struct SGD {
    lr: f32,
    momentum: f32,
    weight_decay: f32,
    velocities: HashMap<TensorId, Tensor>,
}

impl SGD {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            momentum: 0.0,
            weight_decay: 0.0,
            velocities: HashMap::new(),
        }
    }

    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for SGD {
    fn name(&self) -> &'static str {
        "SGD"
    }

    fn learning_rate(&self) -> f32 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn apply_gradients(&mut self, grads_and_vars: &[(Option<Tensor>, Variable)]) -> Result<()> {
        for (grad_opt, var) in grads_and_vars {
            let Some(grad) = grad_opt else { continue };
            let mut g = grad.clone();
            if self.weight_decay > 0.0 {
                g = g.add(&var.value().mul_scalar(self.weight_decay)?)?;
            }
            if self.momentum > 0.0 {
                let v = if let Some(prev) = self.velocities.get(&var.id()) {
                    prev.mul_scalar(self.momentum)?.add(&g)?
                } else {
                    g.clone()
                };
                self.velocities.insert(var.id(), v.clone());
                var.assign_sub(&v.mul_scalar(self.lr)?)?;
            } else {
                var.assign_sub(&g.mul_scalar(self.lr)?)?;
            }
        }
        Ok(())
    }
}

/// Adam / AdamW optimizer (`tf.keras.optimizers.Adam`).
#[derive(Debug, Clone)]
pub struct Adam {
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    step: u64,
    m: HashMap<TensorId, Tensor>,
    v: HashMap<TensorId, Tensor>,
}

impl Adam {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-7,
            weight_decay: 0.0,
            step: 0,
            m: HashMap::new(),
            v: HashMap::new(),
        }
    }

    pub fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn with_epsilon(mut self, epsilon: f32) -> Self {
        self.epsilon = epsilon;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for Adam {
    fn name(&self) -> &'static str {
        "Adam"
    }

    fn learning_rate(&self) -> f32 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn apply_gradients(&mut self, grads_and_vars: &[(Option<Tensor>, Variable)]) -> Result<()> {
        self.step += 1;
        let t = self.step as f32;
        let bias_corr1 = 1.0 - self.beta1.powf(t);
        let bias_corr2 = 1.0 - self.beta2.powf(t);

        for (grad_opt, var) in grads_and_vars {
            let Some(grad) = grad_opt else { continue };

            // Decoupled weight decay (AdamW) when weight_decay > 0
            if self.weight_decay > 0.0 {
                let decay = var.value().mul_scalar(self.lr * self.weight_decay)?;
                var.assign_sub(&decay)?;
            }

            let m_t = if let Some(prev_m) = self.m.get(&var.id()) {
                prev_m
                    .mul_scalar(self.beta1)?
                    .add(&grad.mul_scalar(1.0 - self.beta1)?)?
            } else {
                grad.mul_scalar(1.0 - self.beta1)?
            };

            let grad_sq = grad.square()?;
            let v_t = if let Some(prev_v) = self.v.get(&var.id()) {
                prev_v
                    .mul_scalar(self.beta2)?
                    .add(&grad_sq.mul_scalar(1.0 - self.beta2)?)?
            } else {
                grad_sq.mul_scalar(1.0 - self.beta2)?
            };

            let m_hat = m_t.div_scalar(bias_corr1)?;
            let v_hat = v_t.div_scalar(bias_corr2)?;
            let denom = v_hat.sqrt()?.add_scalar(self.epsilon)?;
            let update = m_hat.div(&denom)?.mul_scalar(self.lr)?;

            var.assign_sub(&update)?;
            self.m.insert(var.id(), m_t);
            self.v.insert(var.id(), v_t);
        }
        Ok(())
    }
}

/// RMSprop optimizer (`tf.keras.optimizers.RMSprop`).
#[derive(Debug, Clone)]
pub struct RMSprop {
    lr: f32,
    rho: f32,
    epsilon: f32,
    cache: HashMap<TensorId, Tensor>,
}

impl RMSprop {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            rho: 0.9,
            epsilon: 1e-7,
            cache: HashMap::new(),
        }
    }

    pub fn with_rho(mut self, rho: f32) -> Self {
        self.rho = rho;
        self
    }
}

impl Optimizer for RMSprop {
    fn name(&self) -> &'static str {
        "RMSprop"
    }

    fn learning_rate(&self) -> f32 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn apply_gradients(&mut self, grads_and_vars: &[(Option<Tensor>, Variable)]) -> Result<()> {
        for (grad_opt, var) in grads_and_vars {
            let Some(grad) = grad_opt else { continue };
            let g2 = grad.square()?;
            let acc = if let Some(prev) = self.cache.get(&var.id()) {
                prev.mul_scalar(self.rho)?
                    .add(&g2.mul_scalar(1.0 - self.rho)?)?
            } else {
                g2.mul_scalar(1.0 - self.rho)?
            };
            let denom = acc.sqrt()?.add_scalar(self.epsilon)?;
            let update = grad.div(&denom)?.mul_scalar(self.lr)?;
            var.assign_sub(&update)?;
            self.cache.insert(var.id(), acc);
        }
        Ok(())
    }
}

// Checkpoints use stable parameter order instead of process-local variable IDs.
impl Adam {
    pub(crate) fn iterations(&self) -> u64 {
        self.step
    }
    pub(crate) fn moments(&self, var: &Variable) -> Result<(Vec<f32>, Vec<f32>)> {
        let values = |map: &HashMap<TensorId, Tensor>| match map.get(&var.id()) {
            Some(t) => t.to_vec(),
            None if self.step == 0 => Ok(vec![0.; var.shape().numel()]),
            _ => Err(crate::sequence::invalid("missing optimizer state")),
        };
        Ok((values(&self.m)?, values(&self.v)?))
    }
    pub(crate) fn restore_moments(
        &mut self,
        step: u64,
        var: &Variable,
        m: Vec<f32>,
        v: Vec<f32>,
    ) -> Result<()> {
        self.step = step;
        self.m.insert(var.id(), Tensor::from_vec(m, var.shape())?);
        self.v.insert(var.id(), Tensor::from_vec(v, var.shape())?);
        Ok(())
    }
}
