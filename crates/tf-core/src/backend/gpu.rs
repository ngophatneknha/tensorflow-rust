//! Explicit host-to-device compute. A device and its pipelines are reused across calls.
use super::*;
use pollster::block_on;
use wgpu::util::DeviceExt;

fn fail(e: impl std::fmt::Display) -> TfError {
    TfError::InvalidArgument(format!("WGPU: {e}"))
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub device: Device,
    pub name: String,
    pub api: String,
    pub software: bool,
    pub shader_f16: bool,
}
struct Entry {
    adapter: wgpu::Adapter,
    backend: OnceLock<Result<WgpuBackend>>,
}
fn entries() -> &'static [Entry] {
    static LIST: OnceLock<Vec<Entry>> = OnceLock::new();
    LIST.get_or_init(|| {
        let instance = wgpu::Instance::default();
        let mut adapters = block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
        // Exclude DX12 software renderers: WARP produced incorrect multi-tile
        // writes in the f64 conformance suite. Vulkan software remains available.
        adapters.retain(|adapter| {
            let info = adapter.get_info();
            !(info.device_type == wgpu::DeviceType::Cpu && info.backend == wgpu::Backend::Dx12)
        });
        adapters.sort_by_key(|a| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        });
        adapters
            .into_iter()
            .map(|adapter| Entry {
                adapter,
                backend: OnceLock::new(),
            })
            .collect()
    })
}
/// Adapters in device index order, preferring discrete GPUs. Software devices are labeled.
pub fn gpu_adapters() -> Vec<GpuInfo> {
    entries()
        .iter()
        .enumerate()
        .map(|(index, e)| {
            let info = e.adapter.get_info();
            GpuInfo {
                device: Device::Gpu(index),
                name: info.name,
                api: format!("{:?}", info.backend),
                shader_f16: e.adapter.features().contains(wgpu::Features::SHADER_F16),
                software: info.device_type == wgpu::DeviceType::Cpu,
            }
        })
        .collect()
}
pub(crate) fn get(index: usize) -> Result<&'static WgpuBackend> {
    let entry = entries()
        .get(index)
        .ok_or(TfError::UnsupportedDevice(Device::Gpu(index)))?;
    entry
        .backend
        .get_or_init(|| WgpuBackend::new(&entry.adapter, index))
        .as_ref()
        .map_err(Clone::clone)
}

pub struct WgpuBackend {
    index: usize,
    gpu: wgpu::Device,
    queue: wgpu::Queue,
    gemm: wgpu::ComputePipeline,
    flash: wgpu::ComputePipeline,
}

fn pipeline(gpu: &wgpu::Device, source: &str) -> Result<wgpu::ComputePipeline> {
    let errors = gpu.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let p = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = block_on(errors.pop()) {
        return Err(fail(e));
    }
    Ok(p)
}

impl WgpuBackend {
    fn new(adapter: &wgpu::Adapter, index: usize) -> Result<Self> {
        let desc = wgpu::DeviceDescriptor {
            required_features: adapter.features() & wgpu::Features::SHADER_F16,
            ..Default::default()
        };
        let (gpu, queue) = block_on(adapter.request_device(&desc)).map_err(fail)?;
        let gemm = pipeline(&gpu, include_str!("matmul.wgsl"))?;
        let flash = pipeline(&gpu, include_str!("flash.wgsl"))?;
        Ok(Self {
            index,
            gpu,
            queue,
            gemm,
            flash,
        })
    }
    pub(crate) fn flash(
        &self,
        [q, k, v]: [&[f32]; 3],
        [rows, keys, d]: [usize; 3],
        causal: bool,
    ) -> Result<Vec<f32>> {
        if d > 128 {
            return Err(fail("flash head width must not exceed 128"));
        }
        let groups = [rows.div_ceil(8), q.len() / rows / d, 1];
        let dims = [
            rows as u32,
            keys as u32,
            d as u32,
            u32::from(causal),
            keys as u32,
        ];
        self.compute(
            &self.flash,
            &[
                bytemuck::cast_slice(q),
                bytemuck::cast_slice(k),
                bytemuck::cast_slice(v),
                bytemuck::cast_slice(&dims),
            ],
            groups,
            q.len(),
        )
    }
    fn check(&self, groups: [usize; 3], elements: usize) -> Result<()> {
        let limits = self.gpu.limits();
        let max = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if elements as u64 > max / 4
            || groups
                .iter()
                .any(|&n| n == 0 || n > limits.max_compute_workgroups_per_dimension as usize)
        {
            return Err(fail("tensor or workgroup count exceeds adapter limits"));
        }
        Ok(())
    }
    fn compute(
        &self,
        pipeline: &wgpu::ComputePipeline,
        inputs: &[&[u8]],
        groups: [usize; 3],
        elements: usize,
    ) -> Result<Vec<f32>> {
        self.check(groups, elements)?;
        for input in inputs {
            self.check(groups, input.len() / 4)?;
        }
        let errors = self.gpu.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.gpu.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let usage = wgpu::BufferUsages::STORAGE;
        let buffers: Vec<_> = inputs
            .iter()
            .map(|bytes| {
                self.gpu
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: bytes,
                        usage,
                    })
            })
            .collect();
        let size = (elements * 4) as u64;
        let alloc = |usage| {
            self.gpu.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = alloc(usage | wgpu::BufferUsages::COPY_SRC);
        let readback = alloc(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let bindings: Vec<_> = buffers
            .iter()
            .chain([&output])
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = self.gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings,
        });
        let mut encoder = self.gpu.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        self.queue.submit([encoder.finish()]);
        let oom = block_on(memory.pop());
        let validation = block_on(errors.pop());
        if let Some(e) = oom.or(validation) {
            return Err(fail(e));
        }
        self.read_f32(&readback)
    }
    fn read_f32(&self, readback: &wgpu::Buffer) -> Result<Vec<f32>> {
        let (send, recv) = std::sync::mpsc::channel();
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = send.send(status);
        });
        self.gpu
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(fail)?;
        recv.recv().map_err(fail)?.map_err(fail)?;
        let mapped = slice.get_mapped_range().map_err(fail)?;
        let values = bytemuck::try_cast_slice::<u8, f32>(&mapped)
            .map_err(fail)?
            .to_vec();
        drop(mapped);
        readback.unmap();
        Ok(values)
    }
}

impl Backend for WgpuBackend {
    fn name(&self) -> &'static str {
        "wgpu"
    }
    fn device(&self) -> Device {
        Device::Gpu(self.index)
    }
    fn matmul(&self, a: &TensorView<'_>, b: &TensorView<'_>, out: &Shape) -> Result<Storage> {
        let (&[ref ad @ .., m, k], &[ref bd @ .., kb, n]) = (a.shape.dims(), b.shape.dims()) else {
            return Err(fail("expected matrices"));
        };
        let (ad, bd) = (Shape::new(ad), Shape::new(bd));
        let batch = ad.broadcast_with(&bd)?;
        if k != kb || out.dims() != [batch.dims(), &[m, n]].concat() {
            return Err(fail("incompatible matrix shapes"));
        }
        if out.numel() == 0 {
            return Ok(Storage::from_vec(vec![]));
        }
        let groups = [n.div_ceil(16), m.div_ceil(16), batch.numel()];
        self.check(groups, out.numel())?;
        self.check(groups, a.numel())?;
        self.check(groups, b.numel())?;
        if k == 0 {
            return Ok(Storage::from_vec(vec![0.; out.numel()]));
        }
        let sa = ad.broadcast_strides(&ad.contiguous_strides(), &batch)?;
        let sb = bd.broadcast_strides(&bd.contiguous_strides(), &batch)?;
        let mut dims = vec![m as u32, k as u32, n as u32];
        for i in 0..batch.numel() {
            let (mut r, mut x, mut y) = (i, 0, 0);
            for j in (0..batch.rank()).rev() {
                let t = r % batch.dims()[j];
                x += t * sa[j];
                y += t * sb[j];
                r /= batch.dims()[j];
            }
            dims.extend([(x * m * k) as u32, (y * k * n) as u32]);
        }
        fn data<'a>(view: &TensorView<'a>) -> Result<std::borrow::Cow<'a, [f32]>> {
            if view.is_contiguous() {
                Ok(std::borrow::Cow::Borrowed(
                    &view.storage.cpu_slice()?[..view.numel()],
                ))
            } else {
                Ok(std::borrow::Cow::Owned(cpu::to_contiguous_vec(view)?))
            }
        }
        let lhs = data(a)?;
        let rhs = data(b)?;
        let out = self.compute(
            &self.gemm,
            &[
                bytemuck::cast_slice(&lhs),
                bytemuck::cast_slice(&rhs),
                bytemuck::cast_slice(&dims),
            ],
            groups,
            out.numel(),
        )?;
        Ok(Storage::from_vec(out))
    }

    // Non-accelerated primitives on this hybrid backend use host storage.
    fn contiguous(&self, view: &TensorView<'_>) -> Result<Storage> {
        cpu::CpuBackend.contiguous(view)
    }
    fn binary_op(
        &self,
        op: BinaryOp,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage> {
        cpu::CpuBackend.binary_op(op, a, b, out_shape)
    }
    fn unary_op(&self, op: UnaryOp, a: &TensorView<'_>) -> Result<Storage> {
        cpu::CpuBackend.unary_op(op, a)
    }
    fn leaky_relu(&self, a: &TensorView<'_>, alpha: f32) -> Result<Storage> {
        cpu::CpuBackend.leaky_relu(a, alpha)
    }
    fn clamp(&self, a: &TensorView<'_>, min: f32, max: f32) -> Result<Storage> {
        cpu::CpuBackend.clamp(a, min, max)
    }
    fn where_cond(
        &self,
        cond: &TensorView<'_>,
        x: &TensorView<'_>,
        y: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage> {
        cpu::CpuBackend.where_cond(cond, x, y, out_shape)
    }
    fn reduce(
        &self,
        op: ReduceOp,
        a: &TensorView<'_>,
        axes: &[usize],
        out_shape: &Shape,
    ) -> Result<Storage> {
        cpu::CpuBackend.reduce(op, a, axes, out_shape)
    }
    fn argmax(&self, a: &TensorView<'_>, axis: usize) -> Result<(Vec<usize>, Shape)> {
        cpu::CpuBackend.argmax(a, axis)
    }
    fn conv2d_nhwc(
        &self,
        input: &TensorView<'_>,
        kernel: &TensorView<'_>,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Storage, Shape)> {
        cpu::CpuBackend.conv2d_nhwc(input, kernel, strides, padding)
    }
    fn conv2d_nhwc_backward_input(
        &self,
        grad_out: &TensorView<'_>,
        kernel: &TensorView<'_>,
        input_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Storage> {
        cpu::CpuBackend.conv2d_nhwc_backward_input(grad_out, kernel, input_shape, strides, padding)
    }
    fn conv2d_nhwc_backward_kernel(
        &self,
        input: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        kernel_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Storage> {
        cpu::CpuBackend.conv2d_nhwc_backward_kernel(input, grad_out, kernel_shape, strides, padding)
    }
    fn max_pool2d_nhwc(
        &self,
        input: &TensorView<'_>,
        pool_size: [usize; 2],
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Storage, Shape, Vec<usize>)> {
        cpu::CpuBackend.max_pool2d_nhwc(input, pool_size, strides, padding)
    }
    fn max_pool2d_nhwc_backward(
        &self,
        grad_out: &TensorView<'_>,
        argmax_indices: &[usize],
        input_shape: &Shape,
    ) -> Result<Storage> {
        cpu::CpuBackend.max_pool2d_nhwc_backward(grad_out, argmax_indices, input_shape)
    }
}

mod resident;
pub use resident::{
    GpuIds, GpuKvCache, GpuMatrix, GpuPrecision, GpuQuantizedMatrix, GpuSampler, GpuSession,
    GpuStats, GpuTensor, PoolStats, Quantization, UpdateRule,
};
