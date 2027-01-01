use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Quantization {
    Int4 = 4,
    Int8 = 8,
}

/// Symmetric weight-only quantization of an effective `[input,output]` matrix.
/// Each output channel owns its scale and a whole number of packed words.
pub struct GpuQuantizedMatrix {
    words: GpuTensor,
    scales: GpuTensor,
    bits: Quantization,
    k: usize,
    n: usize,
}

impl GpuTensor {
    pub fn quantize(&self, bits: Quantization, transpose: bool) -> Result<GpuQuantizedMatrix> {
        let &[a, b] = self.dims() else {
            return Err(fail("quantization expects a matrix"));
        };
        let (k, n) = if transpose { (b, a) } else { (a, b) };
        let stride = k.div_ceil(32 / bits as usize);
        let words = self.session.output([n, stride])?;
        let scales = self.session.output([n])?;
        self.session.dispatch(
            &self.session.0.quantize,
            &[self],
            &[
                k as u32,
                n as u32,
                bits as u32,
                transpose as u32,
                stride as u32,
            ],
            &[&words, &scales],
            grid(n),
        )?;
        Ok(GpuQuantizedMatrix {
            words,
            scales,
            bits,
            k,
            n,
        })
    }
}
impl GpuQuantizedMatrix {
    pub fn storage_bytes(&self) -> u64 {
        self.words.buffer.raw.size() + self.scales.buffer.raw.size()
    }
    fn run(&self, x: &GpuTensor, shape: [usize; 2], mode: u32) -> Result<GpuTensor> {
        let s = self.words.session();
        let y = s.output(shape)?;
        s.dispatch(
            &s.0.quantized,
            &[&self.words, &self.scales, x],
            &[
                self.k as u32,
                self.n as u32,
                self.bits as u32,
                self.words.dims()[1] as u32,
                y.numel() as u32,
                mode,
            ],
            &[&y],
            grid(y.numel()),
        )?;
        Ok(y)
    }
    pub fn matmul(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let &[m, k] = x.dims() else {
            return Err(fail("expected matrix"));
        };
        if k != self.k {
            return Err(fail("wrong quantized input width"));
        }
        self.run(x, [m, self.n], 0)
    }
    /// Gather columns of the projection as rows of its tied token table.
    pub fn embedding(&self, ids: &GpuIds) -> Result<GpuTensor> {
        if ids.vocab != self.n {
            return Err(fail("wrong quantized vocabulary"));
        }
        self.run(&ids.ids, [ids.ids.numel(), self.k], 1)
    }
    pub fn dequantize(&self) -> Result<GpuTensor> {
        self.run(&self.scales, [self.k, self.n], 2)
    }
}
