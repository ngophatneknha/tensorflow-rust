//! Pre-normalized Transformer stacks for embedded sequences.
use crate::{
    sequence::*, Activation, Dense, Dropout, Initializer, Layer, LayerNorm, Model,
    MultiHeadAttention,
};
use tf_autograd::{TrackedTensor as T, Variable};
use tf_core::{Result, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct TransformerConfig {
    pub width: usize,
    pub heads: usize,
    pub ff_width: usize,
    /// Number of independent blocks in each stack.
    pub depth: usize,
    pub dropout: f32,
}
impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            width: 64,
            heads: 4,
            ff_width: 128,
            depth: 2,
            dropout: 0.1,
        }
    }
}
impl TransformerConfig {
    fn validate(self) -> Result<()> {
        matrix(self.width, self.ff_width)?;
        matrix(self.width, self.width)?;
        matrix(self.depth, std::mem::size_of::<Block>())?;
        if self.width < 2
            || self.heads == 0
            || !self.width.is_multiple_of(self.heads)
            || !(0.0..1.).contains(&self.dropout)
        {
            return Err(invalid(
                "expected width >= 2, heads dividing width and dropout in [0,1)",
            ));
        }
        Ok(())
    }
}

/// Absolute position vectors `[1,time,width]`, including a final sine for odd widths.
pub fn sinusoidal_positions(time: usize, width: usize) -> Result<Tensor> {
    matrix(time, width)?;
    let mut data = Vec::with_capacity(time * width);
    let frequencies = (0..width.div_ceil(2))
        .map(|i| 10_000_f64.powf(-2. * i as f64 / width as f64))
        .collect::<Vec<_>>();
    for t in 0..time {
        for (i, freq) in frequencies.iter().enumerate() {
            let (s, c) = (t as f64 * freq).sin_cos();
            data.push(s as f32);
            if 2 * i + 1 < width {
                data.push(c as f32);
            }
        }
    }
    Tensor::from_vec(data, [1, time, width])
}

fn visible(
    batch: usize,
    q: usize,
    k: usize,
    queries: Option<&[usize]>,
    keys: Option<&[usize]>,
) -> Result<Option<Tensor>> {
    if queries.is_none() && keys.is_none() {
        return Ok(None);
    }
    matrix(batch * q, k)?;
    let mut keep = Vec::with_capacity(batch * q * k);
    for b in 0..batch {
        let nq = queries.map_or(q, |v| v[b]);
        let nk = keys.map_or(k, |v| v[b]);
        for i in 0..q {
            keep.extend((0..k).map(|j| i < nq && j < nk));
        }
    }
    Ok(Some(Tensor::from_vec_bool(keep, [batch, q, k])?))
}

#[derive(Clone, Debug)]
struct Block {
    norm: LayerNorm,
    attention: MultiHeadAttention,
    cross: Option<(LayerNorm, MultiHeadAttention)>,
    ff_norm: LayerNorm,
    up: Dense,
    down: Dense,
}
impl Block {
    fn new(c: TransformerConfig, id: usize, decoder: bool) -> Result<Self> {
        let kind = if decoder { "decoder" } else { "encoder" };
        let prefix = format!("{kind}_{id}");
        let norm = || LayerNorm::new(c.width, 1e-5);
        let attention = |label| {
            MultiHeadAttention::named(c.width, c.heads, c.dropout, &format!("{prefix}/{label}"))
        };
        let dense = |input, output, activation, part| {
            Dense::with_options(
                input,
                output,
                activation,
                true,
                Initializer::GlorotUniform,
                format!("{prefix}/{part}"),
            )
        };
        Ok(Self {
            norm: norm(),
            attention: attention("self")?.causal(decoder),
            cross: if decoder {
                Some((norm(), attention("cross")?))
            } else {
                None
            },
            ff_norm: norm(),
            up: dense(c.width, c.ff_width, Activation::Gelu, "expand"),
            down: dense(c.ff_width, c.width, Activation::Linear, "project"),
        })
    }
    fn variables(&self) -> Vec<Variable> {
        let mut vars = self.norm.trainable_variables();
        vars.extend(self.attention.trainable_variables());
        if let Some((norm, attn)) = &self.cross {
            vars.extend(norm.trainable_variables());
            vars.extend(attn.trainable_variables());
        }
        vars.extend(self.ff_norm.trainable_variables());
        vars.extend(self.up.trainable_variables());
        vars.extend(self.down.trainable_variables());
        vars
    }
}

#[derive(Debug, Clone)]
struct Stack {
    width: usize,
    blocks: Vec<Block>,
    norm: LayerNorm,
    dropout: Dropout,
}
impl Stack {
    fn new(c: TransformerConfig, decoder: bool) -> Result<Self> {
        c.validate()?;
        let blocks = (0..c.depth)
            .map(|id| Block::new(c, id, decoder))
            .collect::<Result<_>>()?;
        Ok(Self {
            width: c.width,
            blocks,
            norm: LayerNorm::new(c.width, 1e-5),
            dropout: Dropout::new(c.dropout),
        })
    }
    fn run(
        &self,
        x: &T,
        lengths: Option<&[usize]>,
        memory: Option<&T>,
        source_lengths: Option<&[usize]>,
        training: bool,
    ) -> Result<T> {
        let (b, t) = sequence(x, self.width)?;
        lengths_ok(lengths, b, t)?;
        let mask = visible(b, t, t, lengths, lengths)?;
        let cross_mask = if let Some(memory) = memory {
            let (bs, s) = sequence(memory, self.width)?;
            if b != bs {
                return Err(invalid("encoder and decoder batches differ"));
            }
            lengths_ok(source_lengths, b, s)?;
            visible(b, t, s, lengths, source_lengths)?
        } else {
            None
        };
        let drop = |x: &T| self.dropout.call(x, training);
        let mut z = drop(&x.add(&sinusoidal_positions(t, self.width)?.into())?)?;
        for block in &self.blocks {
            let y = block.norm.call(&z, training)?;
            let update = block
                .attention
                .attend(&y, &y, &y, mask.as_ref(), training)?
                .0;
            z = z.add(&drop(&update)?)?;
            if let Some((norm, attention)) = &block.cross {
                let mem = memory.ok_or_else(|| invalid("missing encoder memory"))?;
                let y = norm.call(&z, training)?;
                let update = attention
                    .attend(&y, mem, mem, cross_mask.as_ref(), training)?
                    .0;
                z = z.add(&drop(&update)?)?;
            }
            let ff = block
                .up
                .call(&block.ff_norm.call(&z, training)?, training)?;
            let update = block.down.call(&drop(&ff)?, training)?;
            z = z.add(&drop(&update)?)?;
        }
        let out = self.norm.call(&z, training)?;
        if let Some(lengths) = lengths {
            let valid = lengths
                .iter()
                .flat_map(|&n| (0..t).map(move |i| f32::from(i < n)))
                .collect();
            out.apply_mask(Tensor::from_vec(valid, [b, t, 1])?)
        } else {
            Ok(out)
        }
    }
    fn variables(&self) -> Vec<Variable> {
        self.blocks
            .iter()
            .flat_map(Block::variables)
            .chain(self.norm.trainable_variables())
            .collect()
    }
}

/// Encoder for `[batch, time, width]` embeddings. Includes sinusoidal positions.
#[derive(Debug, Clone)]
pub struct TransformerEncoder(Stack);
impl TransformerEncoder {
    pub fn new(c: TransformerConfig) -> Result<Self> {
        Ok(Self(Stack::new(c, false)?))
    }
    /// Optionally restrict each position to the prefix ending at that position.
    pub fn causal(mut self, enabled: bool) -> Self {
        for block in &mut self.0.blocks {
            block.attention = block.attention.clone().causal(enabled);
        }
        self
    }
    pub fn encode(&self, x: &T, lengths: Option<&[usize]>, training: bool) -> Result<T> {
        self.0.run(x, lengths, None, None, training)
    }
}
impl Layer for TransformerEncoder {
    fn name(&self) -> &str {
        "transformer_encoder"
    }
    fn layer_type(&self) -> &'static str {
        "TransformerEncoder"
    }
    fn call(&self, x: &T, training: bool) -> Result<T> {
        self.encode(x, None, training)
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        self.0.variables()
    }
}

/// Encoder-decoder model. Inputs are continuous source and right-shifted
/// decoder embeddings. Output is the stack of decoder hidden vectors.
#[derive(Debug, Clone)]
pub struct Transformer {
    encoder: TransformerEncoder,
    decoder: Stack,
}
impl Transformer {
    pub fn new(c: TransformerConfig) -> Result<Self> {
        Ok(Self {
            encoder: TransformerEncoder::new(c)?,
            decoder: Stack::new(c, true)?,
        })
    }
    pub fn encode(&self, source: &T, lengths: Option<&[usize]>, training: bool) -> Result<T> {
        self.encoder.encode(source, lengths, training)
    }
    /// Reuse encoder memory across decoder calls. The decoder recomputes its prefix.
    pub fn decode(
        &self,
        memory: &T,
        target: &T,
        source_lengths: Option<&[usize]>,
        target_lengths: Option<&[usize]>,
        training: bool,
    ) -> Result<T> {
        self.decoder.run(
            target,
            target_lengths,
            Some(memory),
            source_lengths,
            training,
        )
    }
    pub fn transform(
        &self,
        source: &T,
        target: &T,
        source_lengths: Option<&[usize]>,
        target_lengths: Option<&[usize]>,
        training: bool,
    ) -> Result<T> {
        let memory = self.encode(source, source_lengths, training)?;
        self.decode(&memory, target, source_lengths, target_lengths, training)
    }
}
impl Model for Transformer {
    fn forward(&self, inputs: &[T], training: bool) -> Result<Vec<T>> {
        let [source, target] = inputs else {
            return Err(invalid("Transformer expects [source, shifted target]"));
        };
        Ok(vec![self.transform(source, target, None, None, training)?])
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        let mut vars = self.encoder.trainable_variables();
        vars.extend(self.decoder.variables());
        vars
    }
}
