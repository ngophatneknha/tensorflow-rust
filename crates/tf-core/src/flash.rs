//! Exact tiled attention. The running maximum and normalizer replace the
//! quadratic matrix of attention probabilities, including during backward.
use crate::{DType, Device, Result, Tensor, TfError};
use rayon::prelude::*;

const TILE: usize = 32;
struct Inputs {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    rows: usize,
    keys: usize,
    d: usize,
    causal: bool,
}
fn invalid() -> TfError {
    TfError::InvalidArgument(
        "expected compatible nonempty f32 [batch,heads,time,width] attention tensors".into(),
    )
}
impl Inputs {
    fn new(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Self> {
        let &[b, h, rows, d] = q.dims() else {
            return Err(invalid());
        };
        let &[bk, hk, keys, dk] = k.dims() else {
            return Err(invalid());
        };
        if [b, h, rows, keys, d].contains(&0)
            || (b, h, d) != (bk, hk, dk)
            || v.dims() != k.dims()
            || (causal && rows > keys)
            || [q, k, v].iter().any(|x| x.dtype() != DType::F32)
        {
            return Err(invalid());
        }
        Ok(Self {
            q: q.contiguous()?,
            k: k.contiguous()?,
            v: v.contiguous()?,
            rows,
            keys,
            d,
            causal,
        })
    }
    fn visible(&self, row: usize) -> usize {
        if self.causal {
            self.keys - self.rows + row + 1
        } else {
            self.keys
        }
    }
    fn forward(&self) -> Result<Tensor> {
        let (q, k, v) = (slice(&self.q), slice(&self.k), slice(&self.v));
        let mut out = vec![0.; q.len()];
        let d = self.d;
        let run = |(i, y): (usize, &mut [f32])| {
            let start = i / self.rows * self.keys * d;
            let end = start + self.visible(i % self.rows) * d;
            online(
                &q[i * d..i * d + d],
                &k[start..end],
                &v[start..end],
                Some(y),
            );
        };
        if q.len().saturating_mul(self.keys) >= 131072 {
            out.par_chunks_mut(d).enumerate().for_each(run);
        } else {
            out.chunks_exact_mut(d).enumerate().for_each(run);
        }
        Tensor::from_vec(out, self.q.shape().clone())
    }
}

fn slice(t: &Tensor) -> &[f32] {
    t.as_f32_slice().expect("validated contiguous f32")
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Process one query at a time, rescaling the previous partial result each
// time a block changes the row maximum. Backward only needs the statistics.
fn online(q: &[f32], k: &[f32], v: &[f32], mut out: Option<&mut [f32]>) -> (f32, f32) {
    let d = q.len();
    let scale = 1. / (d as f32).sqrt();
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.;
    let mut scores = [0.; TILE];
    for (keys, values) in k.chunks(TILE * d).zip(v.chunks(TILE * d)) {
        let prev = max;
        for (s, key) in scores.iter_mut().zip(keys.chunks_exact(d)) {
            *s = dot(q, key) * scale;
            max = max.max(*s);
        }
        let correction = (prev - max).exp();
        sum *= correction;
        if let Some(y) = out.as_deref_mut() {
            for z in y {
                *z *= correction;
            }
        }
        for (&s, value) in scores.iter().zip(values.chunks_exact(d)) {
            let p = (s - max).exp();
            sum += p;
            if let Some(y) = out.as_deref_mut() {
                for (z, x) in y.iter_mut().zip(value) {
                    *z += p * x;
                }
            }
        }
    }
    if let Some(y) = out {
        for z in y {
            *z /= sum;
        }
    }
    (max, sum)
}

/// Exact scaled dot-product attention for f32 tensors in `[B,H,T,D]` layout.
/// Causal queries align with the **end** of the key sequence (KV-cache prefix).
pub fn flash_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    device: Device,
) -> Result<Tensor> {
    let x = Inputs::new(q, k, v, causal)?;
    match device {
        Device::Cpu => x.forward(),
        #[cfg(feature = "wgpu")]
        Device::Gpu(index) => {
            let gpu = crate::backend::gpu::get(index)?;
            let [rows, keys, d] = [x.rows, x.keys, x.d];
            let result = gpu.flash(
                [slice(&x.q), slice(&x.k), slice(&x.v)],
                [rows, keys, d],
                causal,
            )?;
            Tensor::from_vec(result, q.shape().clone())
        }
        #[cfg(not(feature = "wgpu"))]
        other => Err(TfError::UnsupportedDevice(other)),
    }
}

/// First-order CPU VJP. Pass the forward output and its upstream gradient.
/// Recompute probabilities from Q and K instead of storing a score matrix.
pub fn flash_attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    y: &Tensor,
    dy: &Tensor,
    causal: bool,
) -> Result<[Tensor; 3]> {
    let x = Inputs::new(q, k, v, causal)?;
    if [y, dy]
        .iter()
        .any(|a| a.dims() != q.dims() || a.dtype() != DType::F32)
    {
        return Err(invalid());
    }
    let (y, dy) = (y.contiguous()?, dy.contiguous()?);
    let (qs, ks, vs) = (slice(&x.q), slice(&x.k), slice(&x.v));
    let (ys, dys) = (slice(&y), slice(&dy));
    let (mut dq, mut dk, mut dv) = (vec![0.; qs.len()], vec![0.; ks.len()], vec![0.; vs.len()]);
    let d = x.d;
    let scale = 1. / (d as f32).sqrt();
    for (i, query) in qs.chunks_exact(d).enumerate() {
        let row = i * d..(i + 1) * d;
        let g = &dys[row.clone()];
        let delta = dot(g, &ys[row.clone()]);
        let start = i / x.rows * x.keys * d;
        let end = start + x.visible(i % x.rows) * d;
        let (max, sum) = online(query, &ks[start..end], &vs[start..end], None);
        let grad_q = &mut dq[row];
        for j in (start..end).step_by(d) {
            let key = &ks[j..j + d];
            let p = (dot(query, key) * scale - max).exp() / sum;
            let ds = p * (dot(g, &vs[j..j + d]) - delta) * scale;
            for a in 0..d {
                grad_q[a] += ds * key[a];
                dk[j + a] += ds * query[a];
                dv[j + a] += p * g[a];
            }
        }
    }
    Ok([
        Tensor::from_vec(dq, q.shape().clone())?,
        Tensor::from_vec(dk, k.shape().clone())?,
        Tensor::from_vec(dv, v.shape().clone())?,
    ])
}
