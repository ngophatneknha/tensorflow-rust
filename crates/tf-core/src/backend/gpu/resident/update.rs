use super::*;

/// Momentum SGD with coupled L2, or AdamW with decoupled weight decay.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum UpdateRule {
    Sgd {
        lr: f32,
        momentum: f32,
        decay: f32,
    },
    AdamW {
        lr: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        decay: f32,
    },
}
impl UpdateRule {
    pub fn validate(self) -> Result<()> {
        let (lr, decay, b1, b2, eps) = match self {
            Self::Sgd {
                lr,
                momentum,
                decay,
            } => (lr, decay, momentum, 0., 1.),
            Self::AdamW {
                lr,
                beta1,
                beta2,
                epsilon,
                decay,
            } => (lr, decay, beta1, beta2, epsilon),
        };
        if !lr.is_finite()
            || lr <= 0.
            || !decay.is_finite()
            || decay < 0.
            || !(lr * decay).is_finite()
            || !(0.0..1.).contains(&b1)
            || !(0.0..1.).contains(&b2)
            || !eps.is_finite()
            || eps <= 0.
        {
            return Err(fail("invalid optimizer settings"));
        }
        Ok(())
    }
}
impl GpuTensor {
    /// One fused update. Slots are velocity, or both Adam moments, in that order.
    pub fn update(
        &self,
        grad: &Self,
        slots: &[Self],
        rule: UpdateRule,
        step: u64,
    ) -> Result<(Self, Vec<Self>)> {
        rule.validate()?;
        self.aligned(grad)?;
        if step == 0 {
            return Err(fail("steps start at one"));
        }
        let (adam, lr, decay, b1, b2, eps) = match rule {
            UpdateRule::Sgd {
                lr,
                momentum,
                decay,
            } => (false, lr, decay, momentum, 0., 1.),
            UpdateRule::AdamW {
                lr,
                beta1,
                beta2,
                epsilon,
                decay,
            } => (true, lr, decay, beta1, beta2, epsilon),
        };
        if slots.len() != 1 + adam as usize {
            return Err(fail("incorrect slot count"));
        }
        for slot in slots {
            self.aligned(slot)?;
        }
        let next = self.session.output(self.shape.clone())?;
        let m = self.session.output(self.shape.clone())?;
        // SGD does not access the last output binding.
        let v = if adam {
            self.session.output(self.shape.clone())?
        } else {
            self.session.output([1])?
        };
        let p = [
            self.numel() as u32,
            adam as u32,
            lr.to_bits(),
            decay.to_bits(),
            b1.to_bits(),
            b2.to_bits(),
            (1. - b1.powf(step as f32)).to_bits(),
            (1. - b2.powf(step as f32)).to_bits(),
            eps.to_bits(),
        ];
        self.session.dispatch(
            &self.session.0.update,
            &[self, grad, &slots[0], slots.last().unwrap()],
            &p,
            &[&next, &m, &v],
            grid(self.numel()),
        )?;
        Ok((next, if adam { vec![m, v] } else { vec![m] }))
    }
}
