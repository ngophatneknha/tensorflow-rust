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
            &[t as u32, n as u32, d as u32, causal as u32],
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
