use super::*;

/// Precision of matrix operands. NativeF16 multiplies in f16 with f32 sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u32)]
pub enum GpuPrecision {
    F32,
    F16,
    BF16,
    NativeF16,
}

/// Opaque matrix storage, two 16-bit values per word for F16/BF16.
#[derive(Clone)]
pub struct GpuMatrix {
    data: GpuTensor,
    rows: usize,
    cols: usize,
    precision: GpuPrecision,
}

impl GpuSession {
    pub fn supports_native_f16(&self) -> bool {
        self.0
            .backend
            .gpu
            .features()
            .contains(wgpu::Features::SHADER_F16)
    }
    fn native_kernel(&self) -> Result<&ComputePipeline> {
        if !self.supports_native_f16() {
            return Err(fail("native fp16 requires SHADER_F16 on this adapter"));
        }
        self.0
            .half
            .get_or_init(|| pipeline(&self.0.backend.gpu, include_str!("../half.wgsl")))
            .as_ref()
            .map_err(Clone::clone)
    }
    pub fn validate_precision(&self, p: GpuPrecision) -> Result<()> {
        if p == GpuPrecision::NativeF16 {
            self.native_kernel()?;
        }
        Ok(())
    }
}
impl GpuPrecision {
    fn storage(self) -> u32 {
        if self == Self::NativeF16 {
            Self::F16 as u32
        } else {
            self as u32
        }
    }
}
impl GpuTensor {
    pub fn matrix(&self, precision: GpuPrecision) -> Result<GpuMatrix> {
        let &[rows, cols] = self.dims() else {
            return Err(fail("expected matrix"));
        };
        self.session.validate_precision(precision)?;
        let data = if precision == GpuPrecision::F32 {
            self.clone()
        } else {
            let out = self.session.output([self.numel().div_ceil(2)])?;
            self.session.dispatch(
                &self.session.0.pack,
                &[self],
                &[self.numel() as u32, precision.storage(), 0],
                &[&out],
                grid(out.numel()),
            )?;
            out
        };
        Ok(GpuMatrix {
            data,
            rows,
            cols,
            precision,
        })
    }
}
impl GpuMatrix {
    pub fn storage_bytes(&self) -> u64 {
        self.data.buffer.raw.size()
    }
    pub fn unpack(&self) -> Result<GpuTensor> {
        if self.precision == GpuPrecision::F32 {
            return Ok(self.data.clone());
        }
        let s = &self.data.session;
        let out = s.output([self.rows, self.cols])?;
        s.dispatch(
            &s.0.pack,
            &[&self.data],
            &[out.numel() as u32, self.precision.storage(), 1],
            &[&out],
            grid(self.data.numel()),
        )?;
        Ok(out)
    }
    pub fn matmul(&self, w: &Self, tx: bool, tw: bool) -> Result<GpuTensor> {
        self.linear(w, None, tx, tw, false)
    }
    pub(super) fn linear(
        &self,
        w: &Self,
        bias: Option<&GpuTensor>,
        tx: bool,
        tw: bool,
        relu: bool,
    ) -> Result<GpuTensor> {
        let (x, y, u, v) = (self.rows, self.cols, w.rows, w.cols);
        let (m, k) = if tx { (y, x) } else { (x, y) };
        let (inner, n) = if tw { (v, u) } else { (u, v) };
        if inner != k || bias.is_some_and(|b| b.dims() != [n]) {
            return Err(fail("incompatible linear dimensions"));
        }
        let out = self.data.session.output([m, n])?;
        self.data.session.dispatch(
            if self.precision == GpuPrecision::NativeF16 && w.precision == GpuPrecision::NativeF16 {
                self.data.session.native_kernel()?
            } else {
                &self.data.session.0.linear
            },
            &[&self.data, &w.data, bias.unwrap_or(&self.data)],
            &[
                m as u32,
                k as u32,
                n as u32,
                tx as u32,
                tw as u32,
                bias.is_some() as u32,
                relu as u32,
                self.precision.storage(),
                w.precision.storage(),
            ],
            &[&out],
            [n.div_ceil(16), m.div_ceil(16), 1],
        )?;
        Ok(out)
    }
}
