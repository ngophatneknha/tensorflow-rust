//! Causal language modeling with pre-normalization and tied embeddings.
use crate::{sequence::*, Activation, Dense, Embedding, Initializer, Layer, Model};
use serde::{Deserialize, Serialize};
use tf_autograd::{TrackedTensor as T, Variable};
use tf_core::{
    Device, Result,
    SliceArg::{Ellipsis, Index},
    Tensor,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub width: usize,
    pub heads: usize,
    pub depth: usize,
    pub ff_width: usize,
    pub max_seq_len: usize,
}
impl DecoderConfig {
    pub(crate) fn parameters(self) -> Result<usize> {
        let Self {
            width: d,
            heads,
            depth,
            ff_width: f,
            vocab_size: v,
            max_seq_len: t,
        } = self;
        matrix(d, v)?;
        matrix(d, f)?;
        matrix(d, d)?;
        matrix(t, t)?;
        if heads == 0 || !d.is_multiple_of(heads) || !(d / heads).is_multiple_of(2) || depth == 0 {
            return Err(invalid("expected nonzero depth and even width per head"));
        }
        let block = (d * d)
            .saturating_mul(4)
            .saturating_add((d * f).saturating_mul(3))
            .saturating_add(2 * d);
        let params = block.saturating_mul(depth).saturating_add(v * d + d);
        matrix(params, 1)?;
        Ok(params)
    }
}

fn rms(x: &T, scale: &Variable) -> Result<T> {
    x.div(
        &x.square()?
            .mean_axes(&[-1], true)?
            .add_scalar(1e-5)?
            .sqrt()?,
    )?
    .mul(&scale.read())
}
fn swiglu(gate: &T, up: &T) -> Result<T> {
    gate.mul(&gate.sigmoid()?)?.mul(up)
}

// Adjacent coordinate pairs, in [batch, head, position, channel] order.
struct Rotary {
    cos: T,
    sin: T,
}
impl Rotary {
    fn new(offset: usize, len: usize, d: usize) -> Result<Self> {
        let mut cosine = Vec::with_capacity(len * d / 2);
        let mut sine = Vec::with_capacity(len * d / 2);
        for pos in offset..offset + len {
            for j in (0..d).step_by(2) {
                let angle = (pos as f32) * 10000f32.powf(-(j as f32) / d as f32);
                let (s, c) = angle.sin_cos();
                cosine.push(c);
                sine.push(s);
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cosine, [len, d / 2])?.into(),
            sin: Tensor::from_vec(sine, [len, d / 2])?.into(),
        })
    }
    fn apply(&self, x: &T) -> Result<T> {
        let shape: Vec<_> = x.dims().iter().map(|&n| n as isize).collect();
        let pairs = x.reshape(&[shape[0], shape[1], shape[2], shape[3] / 2, 2])?;
        let a = pairs.slice(&[Ellipsis, Index(0)])?;
        let b = pairs.slice(&[Ellipsis, Index(1)])?;
        let real = a.mul(&self.cos)?.sub(&b.mul(&self.sin)?)?;
        let imag = a.mul(&self.sin)?.add(&b.mul(&self.cos)?)?;
        T::concat(&[&real.expand_dims(-1)?, &imag.expand_dims(-1)?], -1)?.reshape(&shape)
    }
}

struct Block {
    attn_scale: Variable,
    q: Dense,
    k: Dense,
    v: Dense,
    out: Dense,
    ff_scale: Variable,
    gate: Dense,
    up: Dense,
    down: Dense,
}

impl Block {
    fn new(c: DecoderConfig, i: usize) -> Self {
        let (d, f) = (c.width, c.ff_width);
        let scale =
            |name: &str| Variable::named(Tensor::ones([d]), format!("block{i}/{name}"), true);
        let linear = |name: &str, a, b| {
            Dense::with_options(
                a,
                b,
                Activation::Linear,
                false,
                Initializer::GlorotUniform,
                format!("block{i}/{name}"),
            )
        };
        Self {
            attn_scale: scale("attention_norm"),
            q: linear("query", d, d),
            k: linear("key", d, d),
            v: linear("value", d, d),
            out: linear("output", d, d),
            ff_scale: scale("ff_norm"),
            gate: linear("gate", d, f),
            up: linear("up", d, f),
            down: linear("down", f, d),
        }
    }
    fn forward(
        &self,
        x: &T,
        heads: usize,
        rotary: &Rotary,
        mask: Option<&Tensor>,
        device: Device,
        cache: Option<&mut Option<(Tensor, Tensor)>>,
    ) -> Result<T> {
        let (b, t, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let normalized = rms(x, &self.attn_scale)?;
        // All block projections are linear and bias-free.
        let project = |h: &T, l: &Dense| h.matmul_on(&l.kernel.read(), device);
        let split = |linear: &Dense| {
            project(&normalized, linear)?
                .reshape(&[b as isize, t as isize, heads as isize, (d / heads) as isize])?
                .permute(&[0, 2, 1, 3])
        };
        let query = rotary.apply(&split(&self.q)?)?;
        let mut key = rotary.apply(&split(&self.k)?)?;
        let mut value = split(&self.v)?;
        if let Some(slot) = cache {
            if let Some((keys, values)) = slot.as_ref() {
                key = Tensor::concat(&[keys, key.tensor()], 2)?.into();
                value = Tensor::concat(&[values, value.tensor()], 2)?.into();
            }
            *slot = Some((key.tensor().clone(), value.tensor().clone()));
        }
        let attended = if let Some(mask) = mask {
            let scores = query
                .matmul(&key.transpose_axes(-1, -2)?)?
                .div_scalar(((d / heads) as f32).sqrt())?;
            let weights = T::where_cond(mask, &scores, &Tensor::scalar(f32::NEG_INFINITY).into())?
                .softmax(-1)?;
            weights.matmul(&value)?
        } else {
            query.flash_attention(&key, &value, true, device)?
        };
        let merged = attended
            .permute(&[0, 2, 1, 3])?
            .reshape(&[b as isize, t as isize, d as isize])?;
        let h = x.add(&project(&merged, &self.out)?)?;
        let y = rms(&h, &self.ff_scale)?;
        let ff = swiglu(&project(&y, &self.gate)?, &project(&y, &self.up)?)?;
        h.add(&project(&ff, &self.down)?)
    }
}

pub struct DecoderOnlyTransformer {
    config: DecoderConfig,
    embedding: Embedding,
    blocks: Vec<Block>,
    acceleration: Option<Device>,
    scale: Variable,
}

// Private to a single inference request, never reused across weight changes.
#[derive(Default)]
pub(crate) struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    len: usize,
}
impl DecoderOnlyTransformer {
    pub fn new(config: DecoderConfig) -> Result<Self> {
        config.parameters()?;
        Ok(Self {
            config,
            acceleration: None,
            embedding: Embedding::new(config.vocab_size, config.width)?,
            blocks: (0..config.depth).map(|i| Block::new(config, i)).collect(),
            scale: Variable::named(Tensor::ones([config.width]), "final_norm", true),
        })
    }
    /// Select tiled first-order attention and the device for forward matrix products.
    /// Pass None to restore dense CPU attention (including higher derivatives).
    pub fn set_acceleration(&mut self, device: Option<Device>) -> Result<()> {
        if let Some(dev) = device {
            if dev.is_gpu() && self.config.width / self.config.heads > 128 {
                return Err(invalid("flash head width exceeds 128"));
            }
            tf_core::backend::backend_for(dev)?;
        }
        self.acceleration = device;
        Ok(())
    }
    pub fn config(&self) -> DecoderConfig {
        self.config
    }
    /// Integer inputs `[B,T]` yield unnormalized next-token scores `[B,T,V]`.
    pub fn logits(&self, ids: &Tensor) -> Result<T> {
        self.run(ids, None)
    }
    pub(crate) fn run(&self, ids: &Tensor, mut cache: Option<&mut KvCache>) -> Result<T> {
        let &[b, t] = ids.dims() else {
            return Err(invalid("expected [batch,time] IDs"));
        };
        let c = self.config;
        let offset = cache.as_ref().map_or(0, |kv| kv.len);
        if t == 0 || b == 0 || t > c.max_seq_len - offset {
            return Err(invalid("empty input or context length exceeded"));
        }
        let total = offset + t;
        matrix(b * t, c.heads.saturating_mul(total))?;
        let mut x = self.embedding.call(&ids.clone().into(), false)?;
        let rotary = Rotary::new(offset, t, c.width / c.heads)?;
        let device = self.acceleration.unwrap_or(Device::Cpu);
        let mask = if self.acceleration.is_some() {
            None
        } else {
            Some(Tensor::from_vec_bool(
                (0..t)
                    .flat_map(|i| (0..total).map(move |j| j <= offset + i))
                    .collect(),
                [1, 1, t, total],
            )?)
        };
        if let Some(kv) = cache.as_mut() {
            kv.layers.resize(c.depth, None);
        }
        for (i, layer) in self.blocks.iter().enumerate() {
            x = layer.forward(
                &x,
                c.heads,
                &rotary,
                mask.as_ref(),
                device,
                cache.as_mut().map(|kv| &mut kv.layers[i]),
            )?;
        }
        if let Some(kv) = cache {
            kv.len = total;
        }
        rms(&x, &self.scale)?.matmul_on(&self.embedding.weight.read().transpose_axes(0, 1)?, device)
    }
}
impl Model for DecoderOnlyTransformer {
    fn forward(&self, inputs: &[T], _: bool) -> Result<Vec<T>> {
        let [ids] = inputs else {
            return Err(invalid("expected one token tensor"));
        };
        Ok(vec![self.logits(ids.tensor())?])
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        let mut vars = self.embedding.trainable_variables();
        for l in &self.blocks {
            vars.extend(
                [
                    &l.attn_scale,
                    &l.q.kernel,
                    &l.k.kernel,
                    &l.v.kernel,
                    &l.out.kernel,
                    &l.ff_scale,
                    &l.gate.kernel,
                    &l.up.kernel,
                    &l.down.kernel,
                ]
                .into_iter()
                .cloned(),
            );
        }
        vars.push(self.scale.clone());
        vars
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotary_rms_and_gating_match_scalar_equations() -> Result<()> {
        let x: T = Tensor::from_vec(vec![3., 4., -1., 2.], [1, 1, 1, 4])?.into();
        let y = Rotary::new(1, 1, 4)?.apply(&x)?.to_vec()?;
        for (i, (a, b, theta)) in [(3., 4., 1f32), (-1., 2., 0.01)].into_iter().enumerate() {
            assert!((y[2 * i] - (a * theta.cos() - b * theta.sin())).abs() < 1e-6);
            assert!((y[2 * i + 1] - (a * theta.sin() + b * theta.cos())).abs() < 1e-6);
        }
        let n = rms(&x, &Variable::new(Tensor::full([4], 2.)))?.to_vec()?;
        let g = swiglu(&x, &x)?.to_vec()?;
        for (i, z) in x.to_vec()?.into_iter().enumerate() {
            assert!((n[i] - 2. * z / (7.5f32 + 1e-5).sqrt()).abs() < 1e-6);
            assert!((g[i] - z * z / (1. + (-z).exp())).abs() < 2e-6);
        }
        Ok(())
    }
    #[test]
    fn cached_chunks_match_full_causal_attention() -> Result<()> {
        let lm = DecoderOnlyTransformer::new(DecoderConfig {
            vocab_size: 7,
            width: 8,
            heads: 2,
            depth: 2,
            ff_width: 12,
            max_seq_len: 5,
        })?;
        let all = lm
            .logits(&Tensor::from_vec_i64(vec![1, 2, 3, 4, 5], [1, 5])?)?
            .to_vec()?;
        let mut cache = KvCache::default();
        let mut cached = vec![];
        for chunk in [vec![1, 2], vec![3], vec![4, 5]] {
            let n = chunk.len();
            cached.extend(
                lm.run(&Tensor::from_vec_i64(chunk, [1, n])?, Some(&mut cache))?
                    .to_vec()?,
            );
        }
        assert_eq!(cached.len(), all.len());
        for (x, y) in cached.iter().zip(all) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
        Ok(())
    }
}
