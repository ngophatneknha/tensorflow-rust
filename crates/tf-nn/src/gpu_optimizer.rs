//! Versioned GPU optimizer slots. Updating a parameter creates a fresh buffer
//! so a saved forward value cannot be changed underneath a tape.
use crate::sequence::invalid;
use std::collections::HashSet;
use tf_autograd::GpuGradients;
use tf_core::{GpuTensor, Result, UpdateRule};

pub struct GpuOptimizer {
    pub(crate) rule: UpdateRule,
    pub(crate) step: u64,
    pub(crate) states: Vec<(u64, Vec<GpuTensor>)>,
}
impl GpuOptimizer {
    pub fn new(rule: UpdateRule) -> Result<Self> {
        rule.validate()?;
        Ok(Self {
            rule,
            step: 0,
            states: vec![],
        })
    }
    pub fn sgd(lr: f32, momentum: f32, decay: f32) -> Result<Self> {
        Self::new(UpdateRule::Sgd {
            lr,
            momentum,
            decay,
        })
    }
    pub fn adamw(lr: f32, decay: f32) -> Result<Self> {
        Self::new(UpdateRule::AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-7,
            decay,
        })
    }
    pub fn step(&self) -> u64 {
        self.step
    }
    /// Velocity for SGD, or first and second moments for AdamW.
    pub fn slots(&self, index: usize) -> Option<&[GpuTensor]> {
        self.states.get(index).map(|(_, slots)| slots.as_slice())
    }
    /// The same ordered parameter list must be used at every step.
    /// Validate the entire batch before issuing updates. Old clones remain snapshots.
    pub fn apply(&mut self, params: &mut [GpuTensor], grads: &GpuGradients) -> Result<()> {
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("optimizer step overflow"))?;
        if params.is_empty() || (self.step > 0 && self.states.len() != params.len()) {
            return Err(invalid("empty or changed parameter list"));
        }
        let mut seen = HashSet::new();
        let mut gradients = Vec::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            if !p.same_session(&params[0])
                || !seen.insert(p.id())
                || self.states.get(i).is_some_and(|(id, _)| *id != p.id())
            {
                return Err(invalid("duplicate, stale or reordered GPU parameter"));
            }
            gradients.push(
                grads
                    .get(p)
                    .ok_or_else(|| invalid("missing GPU gradient"))?,
            );
        }
        let mut next = Vec::with_capacity(params.len());
        let mut states = Vec::with_capacity(params.len());
        for (i, (p, g)) in params.iter().zip(gradients).enumerate() {
            let initial;
            let slots = if let Some(existing) = self.slots(i) {
                existing
            } else {
                let zeros = p.session().zeros(p.dims().to_vec())?;
                initial = match self.rule {
                    UpdateRule::Sgd { .. } => vec![zeros],
                    UpdateRule::AdamW { .. } => vec![zeros.clone(), zeros],
                };
                &initial
            };
            let (weight, slots) = p.update(g, slots, self.rule, step)?;
            states.push((weight.id(), slots));
            next.push(weight);
        }
        params.clone_from_slice(&next);
        self.states = states;
        self.step = step;
        Ok(())
    }
}
