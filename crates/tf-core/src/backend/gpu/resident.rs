//! Device-local f32 execution. Data transfers are explicit and counted per session.
use super::{block_on, fail, get, pipeline, WgpuBackend};
use crate::{DType, Device, Result, Shape, Tensor};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use wgpu::{util::DeviceExt, Buffer, BufferUsages as Usage, ComputePipeline};

mod pool;
pub use pool::PoolStats;
use pool::{Lease, Pool};
mod sample;
pub use sample::GpuSampler;
mod quantize;
pub use quantize::{GpuQuantizedMatrix, Quantization};
mod precision;
pub use precision::{GpuMatrix, GpuPrecision};
mod language;
pub use language::GpuIds;
mod attention;
pub use attention::GpuKvCache;
mod update;
pub use update::UpdateRule;

/// Tensor transfers exclude small per-dispatch descriptors, counted separately.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuStats {
    pub uploads: u64,
    pub upload_bytes: u64,
    pub readbacks: u64,
    pub read_bytes: u64,
    pub dispatches: u64,
    pub submissions: u64,
    pub descriptor_bytes: u64,
}
#[derive(Default)]
struct Batch {
    encoder: Option<wgpu::CommandEncoder>,
    pending: usize,
    stats: GpuStats,
}
impl Batch {
    fn encoder(&mut self, b: &WgpuBackend) -> &mut wgpu::CommandEncoder {
        self.encoder
            .get_or_insert_with(|| b.gpu.create_command_encoder(&Default::default()))
    }
    fn submit(&mut self, b: &WgpuBackend) {
        if let Some(encoder) = self.encoder.take() {
            b.queue.submit([encoder.finish()]);
            self.stats.submissions += 1;
            self.pending = 0;
        }
    }
}

static NEXT: AtomicU64 = AtomicU64::new(1);

struct Context {
    backend: &'static WgpuBackend,
    batch: Mutex<Batch>,
    pool: Mutex<Pool>,
    pack: ComputePipeline,
    sample: ComputePipeline,
    greedy: ComputePipeline,
    quantize: ComputePipeline,
    quantized: ComputePipeline,
    half: std::sync::OnceLock<Result<ComputePipeline>>,
    tokens: ComputePipeline,
    norm: ComputePipeline,
    heads: ComputePipeline,
    element: ComputePipeline,
    reduce: ComputePipeline,
    linear: ComputePipeline,
    update: ComputePipeline,
    dq: ComputePipeline,
    dkv: ComputePipeline,
}

/// Cloneable command stream. Call synchronize to wait without reading a tensor.
#[derive(Clone)]
pub struct GpuSession(Arc<Context>);

/// A contiguous, nonempty, immutable GPU buffer. Clones share storage and ID.
#[derive(Clone)]
pub struct GpuTensor {
    session: GpuSession,
    buffer: Arc<Lease>,
    shape: Shape,
    id: u64,
}

fn count(shape: &Shape) -> Result<usize> {
    shape
        .dims()
        .iter()
        .try_fold(1usize, |a, &n| a.checked_mul(n))
        .filter(|&n| n > 0 && n <= u32::MAX as usize)
        .ok_or_else(|| fail("empty or oversized GPU tensor"))
}
fn grid(n: usize) -> [usize; 3] {
    let groups = n.div_ceil(128);
    let x = groups.min(65535);
    [x, groups.div_ceil(x), 1]
}
impl GpuSession {
    pub fn new(device: Device) -> Result<Self> {
        Self::with_pool_limit(device, 64 * 1024 * 1024)
    }
    /// Maximum idle tensor storage per session. Zero disables reuse.
    pub fn with_pool_limit(device: Device, limit_bytes: u64) -> Result<Self> {
        let Device::Gpu(i) = device else {
            return Err(fail("GPU session requires a WGPU device"));
        };
        let b = get(i)?;
        let build = |source| pipeline(&b.gpu, source);
        Ok(Self(Arc::new(Context {
            backend: b,
            batch: Default::default(),
            pool: Mutex::new(Pool::new(limit_bytes)),
            half: Default::default(),
            quantize: build(include_str!("quantize.wgsl"))?,
            quantized: build(include_str!("quantized.wgsl"))?,
            sample: build(concat!(
                "const GREEDY:bool=false;\n",
                include_str!("sample.wgsl")
            ))?,
            greedy: build(concat!(
                "const GREEDY:bool=true;\n",
                include_str!("sample.wgsl")
            ))?,
            pack: build(include_str!("pack.wgsl"))?,
            tokens: build(include_str!("tokens.wgsl"))?,
            norm: build(include_str!("norm.wgsl"))?,
            heads: build(include_str!("heads.wgsl"))?,
            element: build(include_str!("element.wgsl"))?,
            linear: build(include_str!("linear.wgsl"))?,
            reduce: build(include_str!("reduce.wgsl"))?,
            update: build(include_str!("update.wgsl"))?,
            dq: build(include_str!("dq.wgsl"))?,
            dkv: build(include_str!("dkv.wgsl"))?,
        })))
    }
    fn batch(&self) -> std::sync::MutexGuard<'_, Batch> {
        self.0.batch.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn stats(&self) -> GpuStats {
        self.batch().stats
    }
    pub fn synchronize(&self) -> Result<()> {
        let b = self.0.backend;
        self.batch().submit(b);
        b.gpu
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(fail)?;
        Ok(())
    }
    fn allocate(&self, shape: Shape, data: Option<&[f32]>, clear: bool) -> Result<GpuTensor> {
        let n = count(&shape)?;
        let b = self.0.backend;
        b.check([1; 3], n)?;
        // Uploads always initialize fresh storage. Queue writes could otherwise
        // overtake earlier unsubmitted reads of a recycled buffer.
        let recycled = if data.is_none() {
            self.pool().take(n as u64 * 4)
        } else {
            None
        };
        let buffer = if let Some(raw) = recycled {
            if clear {
                let mut batch = self.batch();
                batch.encoder(b).clear_buffer(&raw, 0, None);
                batch.pending += 1;
                if batch.pending >= 64 {
                    batch.submit(b);
                }
            }
            self.lease(raw, false)
        } else {
            let usage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
            let errors = b.gpu.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = if let Some(data) = data {
                b.gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(data),
                    usage,
                })
            } else {
                b.gpu.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: n as u64 * 4,
                    usage,
                    mapped_at_creation: false,
                })
            };
            if let Some(e) = block_on(errors.pop()) {
                return Err(fail(e));
            }
            self.lease(buffer, true)
        };
        Ok(GpuTensor {
            session: self.clone(),
            buffer,
            shape,
            id: NEXT.fetch_add(1, Ordering::Relaxed),
        })
    }
    pub fn upload(&self, x: &Tensor) -> Result<GpuTensor> {
        if x.dtype() != DType::F32 {
            return Err(fail("GPU storage requires f32"));
        }
        let x = x.contiguous()?;
        let t = self.allocate(
            x.shape().clone(),
            Some(x.as_f32_slice().ok_or_else(|| fail("expected host data"))?),
            false,
        )?;
        let stats = &mut self.batch().stats;
        stats.uploads += 1;
        stats.upload_bytes += t.buffer.raw.size();
        Ok(t)
    }
    // Only for kernels that overwrite the entire logical output.
    fn output(&self, shape: impl Into<Shape>) -> Result<GpuTensor> {
        self.allocate(shape.into(), None, false)
    }
    /// Reused buffers are explicitly cleared in command order.
    pub fn zeros(&self, shape: impl Into<Shape>) -> Result<GpuTensor> {
        self.allocate(shape.into(), None, true)
    }
    fn dispatch(
        &self,
        kernel: &ComputePipeline,
        inputs: &[&GpuTensor],
        params: &[u32],
        outputs: &[&GpuTensor],
        groups: [usize; 3],
    ) -> Result<()> {
        let b = self.0.backend;
        b.check(groups, params.len())?;
        for t in inputs.iter().chain(outputs) {
            if !Arc::ptr_eq(&self.0, &t.session.0) {
                return Err(fail("tensors belong to different GPU sessions"));
            }
        }
        let desc = b.gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(params),
            usage: Usage::STORAGE,
        });
        let entries: Vec<_> = inputs
            .iter()
            .map(|t| &t.buffer.raw)
            .chain([&desc])
            .chain(outputs.iter().map(|t| &t.buffer.raw))
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let bind = b.gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &kernel.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut batch = self.batch();
        {
            let mut pass = batch.encoder(b).begin_compute_pass(&Default::default());
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
        batch.pending += 1;
        batch.stats.dispatches += 1;
        batch.stats.descriptor_bytes += desc.size();
        if batch.pending >= 64 {
            batch.submit(b);
        }
        Ok(())
    }
}

impl GpuTensor {
    pub fn session(&self) -> &GpuSession {
        &self.session
    }
    /// A zero-copy view with a fresh autodiff identity.
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        if count(&shape)? != self.numel() {
            return Err(fail("reshape changes element count"));
        }
        Ok(Self {
            session: self.session.clone(),
            buffer: self.buffer.clone(),
            shape,
            id: NEXT.fetch_add(1, Ordering::Relaxed),
        })
    }
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn device(&self) -> Device {
        Device::Gpu(self.session.0.backend.index)
    }
    pub fn same_session(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.session.0, &rhs.session.0)
    }
    pub fn download(&self) -> Result<Tensor> {
        let b = self.session.0.backend;
        let size = self.buffer.raw.size();
        let readback = b.gpu.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut batch = self.session.batch();
            batch
                .encoder(b)
                .copy_buffer_to_buffer(&self.buffer.raw, 0, &readback, 0, size);
            batch.submit(b);
            batch.stats.readbacks += 1;
            batch.stats.read_bytes += size;
        }
        Tensor::from_vec(b.read_f32(&readback)?, self.shape.clone())
    }
    fn aligned(&self, rhs: &Self) -> Result<()> {
        if self.shape != rhs.shape || !self.same_session(rhs) {
            return Err(fail("expected equal shapes and same session"));
        }
        Ok(())
    }
    fn element(&self, b: &Self, op: u32, param: u32, shape: &Shape) -> Result<Self> {
        let out = self.session.output(shape.clone())?;
        self.session.dispatch(
            &self.session.0.element,
            &[self, b],
            &[out.numel() as u32, op, param],
            &[&out],
            grid(out.numel()),
        )?;
        Ok(out)
    }
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.aligned(rhs)?;
        self.element(rhs, 0, 0, &self.shape)
    }
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.aligned(rhs)?;
        self.element(rhs, 1, 0, &self.shape)
    }
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.aligned(rhs)?;
        self.element(rhs, 5, 0, &self.shape)
    }
    pub fn relu(&self) -> Result<Self> {
        self.element(self, 2, 0, &self.shape)
    }
    pub fn relu_backward(&self, y: &Self) -> Result<Self> {
        self.aligned(y)?;
        self.element(y, 3, 0, &self.shape)
    }
    pub fn scale(&self, x: f32) -> Result<Self> {
        self.element(self, 6, x.to_bits(), &self.shape)
    }
    pub fn ones_like(&self) -> Result<Self> {
        self.element(self, 8, 1f32.to_bits(), &self.shape)
    }
    pub fn mean_backward(&self, dy: &Self) -> Result<Self> {
        if dy.numel() != 1 {
            return Err(fail("expected scalar upstream gradient"));
        }
        dy.element(self, 7, (1. / self.numel() as f32).to_bits(), &self.shape)
    }
    pub fn add_bias(&self, bias: &Self) -> Result<Self> {
        let &[_, n] = self.dims() else {
            return Err(fail("bias requires a matrix"));
        };
        if bias.dims() != [n] {
            return Err(fail("expected one bias per column"));
        }
        self.element(bias, 4, n as u32, &self.shape)
    }
    fn reduce(&self, rows: usize, cols: usize, scale: f32, shape: Shape) -> Result<Self> {
        let out = self.session.output(shape)?;
        self.session.dispatch(
            &self.session.0.reduce,
            &[self],
            &[rows as u32, cols as u32, scale.to_bits()],
            &[&out],
            [cols, 1, 1],
        )?;
        Ok(out)
    }
    pub fn mean(&self) -> Result<Self> {
        self.reduce(self.numel(), 1, 1. / self.numel() as f32, Shape::scalar())
    }
    pub fn sum_rows(&self) -> Result<Self> {
        let &[m, n] = self.dims() else {
            return Err(fail("expected matrix"));
        };
        self.reduce(m, n, 1., [n].into())
    }
    pub fn matmul(&self, w: &Self) -> Result<Self> {
        self.linear(w, None, false, false, false)
    }
    pub fn matmul_transposed(
        &self,
        w: &Self,
        transpose_x: bool,
        transpose_w: bool,
    ) -> Result<Self> {
        self.linear(w, None, transpose_x, transpose_w, false)
    }
    /// MatMul, bias and optional ReLU in one dispatch, with one output buffer.
    pub fn dense(&self, w: &Self, bias: &Self, relu: bool) -> Result<Self> {
        self.linear(w, Some(bias), false, false, relu)
    }
    fn linear(
        &self,
        w: &Self,
        bias: Option<&Self>,
        tx: bool,
        tw: bool,
        relu: bool,
    ) -> Result<Self> {
        self.matrix(GpuPrecision::F32)?
            .linear(&w.matrix(GpuPrecision::F32)?, bias, tx, tw, relu)
    }
}
