use super::*;

impl GpuTensor {
    fn attention_shape(&self, k: &Self, v: &Self, causal: bool) -> Result<[usize; 4]> {
        let (&[b, h, t, d], &[bk, hk, n, dk]) = (self.dims(), k.dims()) else {
            return Err(fail("expected [B,H,T,D]"));
        };
        k.aligned(v)?;
        if !self.same_session(k) || (b, h, d) != (bk, hk, dk) || d > 128 || (causal && t > n) {
            return Err(fail("incompatible attention shapes, device or head width"));
        }
        Ok([b * h, t, n, d])
    }
    /// Tiled scaled attention with optional bottom-right causal alignment.
    pub fn flash_attention(&self, k: &Self, v: &Self, causal: bool) -> Result<Self> {
        let [heads, t, n, d] = self.attention_shape(k, v, causal)?;
        let out = self.session.output(self.shape.clone())?;
        self.session.dispatch(
            &self.session.0.backend.flash,
            &[self, k, v],
            &[t as u32, n as u32, d as u32, causal as u32, n as u32],
            &[&out],
            [t.div_ceil(8), heads, 1],
        )?;
        Ok(out)
    }
    /// Compute dQ, dK, dV with three floats of saved statistics per query.
    pub fn flash_backward(
        &self,
        k: &Self,
        v: &Self,
        y: &Self,
        dy: &Self,
        causal: bool,
    ) -> Result<[Self; 3]> {
        let [heads, t, n, d] = self.attention_shape(k, v, causal)?;
        self.aligned(y)?;
        self.aligned(dy)?;
        let p = [t as u32, n as u32, d as u32, causal as u32];
        let s = &self.session;
        let dq = s.output(self.shape.clone())?;
        let dk = s.output(k.shape.clone())?;
        let dv = s.output(k.shape.clone())?;
        let stats = s.output([heads, t, 3])?;
        s.dispatch(
            &s.0.dq,
            &[self, k, v, y, dy],
            &p,
            &[&dq, &stats],
            [t.div_ceil(32), heads, 1],
        )?;
        s.dispatch(
            &s.0.dkv,
            &[self, k, v, dy, &stats],
            &p,
            &[&dk, &dv],
            [n.div_ceil(32), heads, 1],
        )?;
        Ok([dq, dk, dv])
    }
}

/// Fixed-capacity cache for one decoder layer. Mutable buffers never
/// escape this type. Only the initialized prefix is visible to attention.
pub struct GpuKvCache {
    key: GpuTensor,
    value: GpuTensor,
    used: usize,
}
impl GpuKvCache {
    pub fn new(s: &GpuSession, heads: usize, capacity: usize, width: usize) -> Result<Self> {
        if width > 128 {
            return Err(fail("head width exceeds 128"));
        }
        let shape = [1, heads, capacity, width];
        Ok(Self {
            key: s.output(shape)?,
            value: s.output(shape)?,
            used: 0,
        })
    }
    pub fn position(&self) -> usize {
        self.used
    }
    pub fn reset(&mut self) {
        self.used = 0;
    }
    /// Append one chunk and attend with bottom-right causal alignment.
    pub fn attend(&mut self, q: &GpuTensor, k: &GpuTensor, v: &GpuTensor) -> Result<GpuTensor> {
        q.aligned(k)?;
        k.aligned(v)?;
        let [heads, t, capacity, d] = q.attention_shape(&self.key, &self.value, true)?;
        let n = self.used + t;
        if n > capacity {
            return Err(fail("KV cache capacity exceeded"));
        }
        let s = q.session();
        let backend = s.0.backend;
        let out = s.output(q.shape.clone())?;
        let groups = [t.div_ceil(8), heads, 1];
        backend.check(groups, 5)?;
        {
            let mut batch = s.batch();
            let encoder = batch.encoder(backend);
            for (src, dst) in [(k, &self.key), (v, &self.value)] {
                for h in 0..heads {
                    let stride = d as u64 * 4;
                    encoder.copy_buffer_to_buffer(
                        &src.buffer.raw,
                        (h * t) as u64 * stride,
                        &dst.buffer.raw,
                        ((h * capacity) + self.used) as u64 * stride,
                        t as u64 * stride,
                    );
                }
            }
        }
        s.dispatch(
            &backend.flash,
            &[q, &self.key, &self.value],
            &[t as u32, n as u32, d as u32, 1, capacity as u32],
            &[&out],
            groups,
        )?;
        self.used = n;
        Ok(out)
    }
}
