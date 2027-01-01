use super::*;

/// Validated row indices with an optional loss mask. IDs through 2^24-1
/// are exact f32 integers, including when passed through the upload API.
#[derive(Clone)]
pub struct GpuIds {
    pub(super) ids: GpuTensor,
    pub(super) vocab: usize,
    ignore: u32,
    active: usize,
}
impl GpuIds {
    pub(super) fn single(ids: GpuTensor, vocab: usize) -> Self {
        Self {
            ids,
            vocab,
            ignore: u32::MAX,
            active: 1,
        }
    }
    pub fn count(&self) -> usize {
        self.ids.numel()
    }
}
impl GpuSession {
    pub fn token_ids(&self, ids: &[usize], vocab: usize, ignore: Option<usize>) -> Result<GpuIds> {
        if ids.is_empty()
            || vocab > 1 << 24
            || ids.iter().any(|&i| i >= vocab)
            || ignore.is_some_and(|i| i >= vocab)
        {
            return Err(fail("invalid vocabulary or token ID"));
        }
        let active = ids.iter().filter(|&&i| Some(i) != ignore).count();
        let data = Tensor::from_vec(ids.iter().map(|&i| i as f32).collect(), [ids.len()])?;
        Ok(GpuIds {
            ids: self.upload(&data)?,
            vocab,
            active,
            ignore: ignore.map_or(u32::MAX, |i| i as u32),
        })
    }
}
impl GpuTensor {
    pub fn silu(&self) -> Result<Self> {
        self.element(self, 9, 0, &self.shape)
    }
    pub fn silu_backward(&self, dy: &Self) -> Result<Self> {
        self.aligned(dy)?;
        dy.element(self, 10, 0, &self.shape)
    }
    pub fn mul_scalar_tensor(&self, scalar: &Self) -> Result<Self> {
        if scalar.numel() != 1 {
            return Err(fail("expected scalar"));
        }
        self.element(scalar, 11, 0, &self.shape)
    }

    fn rows_by_id(&self, ids: &GpuIds, scatter: bool) -> Result<Self> {
        let &[rows, d] = self.dims() else {
            return Err(fail("expected matrix"));
        };
        let n = ids.ids.numel();
        if rows != if scatter { n } else { ids.vocab } {
            return Err(fail("wrong row count"));
        }
        let out = self
            .session
            .output([if scatter { ids.vocab } else { n }, d])?;
        let unused = self.session.output([1])?;
        self.session.dispatch(
            &self.session.0.tokens,
            &[self, &ids.ids],
            &[out.numel() as u32, scatter as u32, d as u32, n as u32, 0, 0],
            &[&out, &unused],
            grid(out.numel()),
        )?;
        Ok(out)
    }
    pub fn embedding(&self, ids: &GpuIds) -> Result<Self> {
        self.rows_by_id(ids, false)
    }
    pub fn scatter_sum(&self, ids: &GpuIds) -> Result<Self> {
        self.rows_by_id(ids, true)
    }

    /// Mean stable cross entropy and its derivative with respect to logits.
    pub fn token_loss(&self, labels: &GpuIds) -> Result<(Self, Self)> {
        let n = labels.ids.numel();
        if self.dims() != [n, labels.vocab] || labels.active == 0 {
            return Err(fail("expected [tokens,vocab] logits and nonempty targets"));
        }
        let losses = self.session.output([n])?;
        let grad = self.session.output(self.shape.clone())?;
        self.session.dispatch(
            &self.session.0.tokens,
            &[self, &labels.ids],
            &[
                n as u32,
                2,
                labels.vocab as u32,
                n as u32,
                labels.ignore,
                labels.active as u32,
            ],
            &[&losses, &grad],
            grid(n),
        )?;
        Ok((
            losses.reduce(n, 1, 1. / labels.active as f32, Shape::scalar())?,
            grad,
        ))
    }

    fn norm(&self, gamma: &Self, dy: Option<&Self>) -> Result<(Self, Self)> {
        let &[n, d] = self.dims() else {
            return Err(fail("expected matrix"));
        };
        if gamma.dims() != [d] {
            return Err(fail("expected RMS scale per channel"));
        }
        if let Some(grad) = dy {
            self.aligned(grad)?;
        }
        let out = self.session.output(self.shape.clone())?;
        let partial = self.session.output(if dy.is_some() {
            self.shape.clone()
        } else {
            [1].into()
        })?;
        self.session.dispatch(
            &self.session.0.norm,
            &[self, gamma, dy.unwrap_or(self)],
            &[n as u32, d as u32, dy.is_some() as u32],
            &[&out, &partial],
            grid(n),
        )?;
        Ok((out, partial))
    }
    pub fn rms_norm(&self, gamma: &Self) -> Result<Self> {
        Ok(self.norm(gamma, None)?.0)
    }
    pub fn rms_backward(&self, gamma: &Self, dy: &Self) -> Result<(Self, Self)> {
        let (dx, partial) = self.norm(gamma, Some(dy))?;
        Ok((dx, partial.sum_rows()?))
    }
    fn permute_heads(
        &self,
        shape: Shape,
        d: usize,
        t: usize,
        h: usize,
        mode: (bool, bool, usize),
    ) -> Result<Self> {
        let (merge, rotate, offset) = mode;
        if offset.saturating_add(t) > 1 << 24 {
            return Err(fail("rotary position exceeds exact f32 range"));
        }
        if !d.is_multiple_of(2) {
            return Err(fail("head width must be even"));
        }
        let out = self.session.output(shape)?;
        self.session.dispatch(
            &self.session.0.heads,
            &[self],
            &[
                self.numel() as u32,
                d as u32,
                t as u32,
                h as u32,
                merge as u32,
                rotate as u32,
                offset as u32,
            ],
            &[&out],
            grid(self.numel() / 2),
        )?;
        Ok(out)
    }
    pub fn split_heads(&self, b: usize, h: usize, rotate: bool) -> Result<Self> {
        self.split_heads_at(b, h, rotate, 0)
    }
    pub fn split_heads_at(&self, b: usize, h: usize, rotate: bool, offset: usize) -> Result<Self> {
        let &[n, width] = self.dims() else {
            return Err(fail("expected matrix"));
        };
        if b == 0 || h == 0 || !n.is_multiple_of(b) || !width.is_multiple_of(h) {
            return Err(fail("invalid batch or head count"));
        }
        let (t, d) = (n / b, width / h);
        self.permute_heads([b, h, t, d].into(), d, t, h, (false, rotate, offset))
    }
    pub fn merge_heads(&self, undo_rotation: bool) -> Result<Self> {
        let &[b, h, t, d] = self.dims() else {
            return Err(fail("expected [batch,heads,time,width]"));
        };
        self.permute_heads([b * t, h * d].into(), d, t, h, (true, undo_rotation, 0))
    }
}
