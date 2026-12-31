use super::{Backend, BinaryOp, Padding, ReduceOp, Storage, TensorView, UnaryOp};
use crate::device::Device;
use crate::error::{Result, TfError};
use crate::shape::Shape;
use rayon::prelude::*;

/// Parallelization threshold: below this element count, sequential execution avoids
/// thread-pool scheduling overhead.
const PAR_THRESHOLD: usize = 16_384;

/// Pure-Rust multi-threaded CPU compute backend.
#[derive(Debug, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

#[inline(always)]
fn apply_binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Pow => a.powf(b),
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Eq => {
            if (a - b).abs() <= f32::EPSILON {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Gt => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Lt => {
            if a < b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Ge => {
            if a >= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Le => {
            if a <= b {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[inline(always)]
fn apply_unary(op: UnaryOp, x: f32) -> f32 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
        UnaryOp::Relu => x.max(0.0),
        UnaryOp::Square => x * x,
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Gelu => {
            // Fast tanh approximation (same as TensorFlow tf.nn.gelu(approximate=True))
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
        }
    }
}

fn to_contiguous_vec(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.storage.cpu_slice()?;
    let n = view.numel();
    if n == 0 {
        return Ok(Vec::new());
    }
    if view.is_contiguous() {
        return Ok(data[..n].to_vec());
    }
    let dims = view.shape.dims();
    let rank = dims.len();
    let mut out = vec![0.0f32; n];
    if rank == 0 {
        out[0] = data[view.offset];
        return Ok(out);
    }
    let mut coords = vec![0usize; rank];
    for slot in &mut out {
        let mut src_idx = view.offset;
        for d in 0..rank {
            src_idx += coords[d] * view.strides[d];
        }
        *slot = data[src_idx];
        // Increment multi-index
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < dims[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(out)
}

#[inline]
fn compute_pad_and_out(
    in_size: usize,
    kernel: usize,
    stride: usize,
    padding: Padding,
) -> Result<(usize, usize)> {
    if in_size == 0 || kernel == 0 || stride == 0 {
        return Err(TfError::InvalidArgument(
            "spatial sizes, kernel sizes and strides must be positive".into(),
        ));
    }
    Ok(match padding {
        Padding::Valid if in_size < kernel => (0, 0),
        Padding::Valid => ((in_size - kernel) / stride + 1, 0),
        Padding::Same => {
            let out_size = in_size.div_ceil(stride);
            let last_window = in_size - (out_size - 1) * stride;
            (out_size, kernel.saturating_sub(last_window) / 2)
        }
    })
}

/// Cache-friendly blocked matrix multiplication: `C[M, N] = A[M, K] * B[K, N]`.
fn matmul_2d_slice(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c.fill(0.0);
    // Use i-k-j loop order so inner loop over j is contiguous and auto-vectorized.
    const BLOCK: usize = 64;
    if m * n * k >= 64 * 64 * 64 && m >= 16 {
        c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for kb in (0..k).step_by(BLOCK) {
                let k_end = (kb + BLOCK).min(k);
                for kk in kb..k_end {
                    let a_val = a_row[kk];
                    let b_row = &b[kk * n..(kk + 1) * n];
                    for j in 0..n {
                        c_row[j] += a_val * b_row[j];
                    }
                }
            }
        });
    } else {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for kk in 0..k {
                let a_val = a_row[kk];
                let b_row = &b[kk * n..(kk + 1) * n];
                for j in 0..n {
                    c_row[j] += a_val * b_row[j];
                }
            }
        }
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn device(&self) -> Device {
        Device::Cpu
    }

    fn contiguous(&self, view: &TensorView<'_>) -> Result<Storage> {
        let n = view.numel();
        if view.is_contiguous() && n == view.storage.len() {
            return Ok(view.storage.clone());
        }
        if view.storage.dtype() == crate::dtype::DType::F32 {
            return Ok(Storage::from_vec(to_contiguous_vec(view)?));
        }
        let dims = view.shape.dims();
        let rank = dims.len();
        let mut phys = Vec::with_capacity(n);
        if n > 0 {
            if rank == 0 {
                phys.push(view.offset);
            } else {
                let mut coords = vec![0usize; rank];
                for _ in 0..n {
                    let mut idx = view.offset;
                    for d in 0..rank {
                        idx += coords[d] * view.strides[d];
                    }
                    phys.push(idx);
                    for d in (0..rank).rev() {
                        coords[d] += 1;
                        if coords[d] < dims[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
            }
        }
        Ok(view.storage.gather_indices(&phys))
    }

    fn binary_op(
        &self,
        op: BinaryOp,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage> {
        let out_n = out_shape.numel();
        if out_n == 0 {
            return Ok(Storage::from_vec(Vec::new()));
        }

        let a_data = a.storage.cpu_slice()?;
        let b_data = b.storage.cpu_slice()?;

        // Fast path 1: same shape, both contiguous
        if a.is_contiguous() && b.is_contiguous() && a.shape == b.shape {
            let a_s = &a_data[..out_n];
            let b_s = &b_data[..out_n];
            let out: Vec<f32> = if out_n >= PAR_THRESHOLD {
                a_s.par_iter()
                    .zip(b_s.par_iter())
                    .map(|(&x, &y)| apply_binary(op, x, y))
                    .collect()
            } else {
                a_s.iter()
                    .zip(b_s.iter())
                    .map(|(&x, &y)| apply_binary(op, x, y))
                    .collect()
            };
            return Ok(Storage::from_vec(out));
        }

        // Fast path 2: contiguous tensor op scalar
        if a.is_contiguous() && b.numel() == 1 && a.shape == out_shape {
            let bv = b_data[b.offset];
            let a_s = &a_data[..out_n];
            let out: Vec<f32> = if out_n >= PAR_THRESHOLD {
                a_s.par_iter().map(|&x| apply_binary(op, x, bv)).collect()
            } else {
                a_s.iter().map(|&x| apply_binary(op, x, bv)).collect()
            };
            return Ok(Storage::from_vec(out));
        }
        if b.is_contiguous() && a.numel() == 1 && b.shape == out_shape {
            let av = a_data[a.offset];
            let b_s = &b_data[..out_n];
            let out: Vec<f32> = if out_n >= PAR_THRESHOLD {
                b_s.par_iter().map(|&y| apply_binary(op, av, y)).collect()
            } else {
                b_s.iter().map(|&y| apply_binary(op, av, y)).collect()
            };
            return Ok(Storage::from_vec(out));
        }

        // General N-D broadcast path
        let a_bstrides = a.shape.broadcast_strides(a.strides, out_shape)?;
        let b_bstrides = b.shape.broadcast_strides(b.strides, out_shape)?;
        let dims = out_shape.dims();
        let rank = dims.len();

        let compute_idx = |flat: usize| -> f32 {
            let mut rem = flat;
            let mut ia = a.offset;
            let mut ib = b.offset;
            for d in (0..rank).rev() {
                let c = rem % dims[d];
                rem /= dims[d];
                ia += c * a_bstrides[d];
                ib += c * b_bstrides[d];
            }
            apply_binary(op, a_data[ia], b_data[ib])
        };

        let out: Vec<f32> = if out_n >= PAR_THRESHOLD {
            (0..out_n).into_par_iter().map(compute_idx).collect()
        } else {
            (0..out_n).map(compute_idx).collect()
        };

        Ok(Storage::from_vec(out))
    }

    fn unary_op(&self, op: UnaryOp, a: &TensorView<'_>) -> Result<Storage> {
        let n = a.numel();
        if n == 0 {
            return Ok(Storage::from_vec(Vec::new()));
        }
        if a.is_contiguous() {
            let data = &a.storage.cpu_slice()?[..n];
            let out: Vec<f32> = if n >= PAR_THRESHOLD {
                data.par_iter().map(|&x| apply_unary(op, x)).collect()
            } else {
                data.iter().map(|&x| apply_unary(op, x)).collect()
            };
            return Ok(Storage::from_vec(out));
        }
        let mut vec = to_contiguous_vec(a)?;
        if n >= PAR_THRESHOLD {
            vec.par_iter_mut().for_each(|x| *x = apply_unary(op, *x));
        } else {
            vec.iter_mut().for_each(|x| *x = apply_unary(op, *x));
        }
        Ok(Storage::from_vec(vec))
    }

    fn leaky_relu(&self, a: &TensorView<'_>, alpha: f32) -> Result<Storage> {
        let mut vec = to_contiguous_vec(a)?;
        for x in &mut vec {
            if *x < 0.0 {
                *x *= alpha;
            }
        }
        Ok(Storage::from_vec(vec))
    }

    fn clamp(&self, a: &TensorView<'_>, min: f32, max: f32) -> Result<Storage> {
        let mut vec = to_contiguous_vec(a)?;
        for x in &mut vec {
            *x = x.clamp(min, max);
        }
        Ok(Storage::from_vec(vec))
    }

    fn where_cond(
        &self,
        cond: &TensorView<'_>,
        x: &TensorView<'_>,
        y: &TensorView<'_>,
        out_shape: &Shape,
    ) -> Result<Storage> {
        let out_n = out_shape.numel();
        let c_data = cond.storage.cpu_slice()?;
        let x_data = x.storage.cpu_slice()?;
        let y_data = y.storage.cpu_slice()?;
        let c_bs = cond.shape.broadcast_strides(cond.strides, out_shape)?;
        let x_bs = x.shape.broadcast_strides(x.strides, out_shape)?;
        let y_bs = y.shape.broadcast_strides(y.strides, out_shape)?;
        let dims = out_shape.dims();
        let rank = dims.len();

        let out: Vec<f32> = (0..out_n)
            .map(|flat| {
                let mut rem = flat;
                let mut ic = cond.offset;
                let mut ix = x.offset;
                let mut iy = y.offset;
                for d in (0..rank).rev() {
                    let coord = rem % dims[d];
                    rem /= dims[d];
                    ic += coord * c_bs[d];
                    ix += coord * x_bs[d];
                    iy += coord * y_bs[d];
                }
                if c_data[ic] != 0.0 {
                    x_data[ix]
                } else {
                    y_data[iy]
                }
            })
            .collect();

        Ok(Storage::from_vec(out))
    }

    fn matmul(&self, a: &TensorView<'_>, b: &TensorView<'_>, out_shape: &Shape) -> Result<Storage> {
        if out_shape.numel() == 0 {
            return Ok(Storage::from_vec(Vec::new()));
        }
        let a_dims = a.shape.dims();
        let b_dims = b.shape.dims();
        let a_rank = a_dims.len();
        let b_rank = b_dims.len();

        let m = a_dims[a_rank - 2];
        let k = a_dims[a_rank - 1];
        let n = b_dims[b_rank - 1];

        let a_contig = if a.is_contiguous() {
            None
        } else {
            Some(to_contiguous_vec(a)?)
        };
        let b_contig = if b.is_contiguous() {
            None
        } else {
            Some(to_contiguous_vec(b)?)
        };
        let a_slice = match &a_contig {
            Some(v) => v.as_slice(),
            None => &a.storage.cpu_slice()?[..a.numel()],
        };
        let b_slice = match &b_contig {
            Some(v) => v.as_slice(),
            None => &b.storage.cpu_slice()?[..b.numel()],
        };

        // Fast 2D path
        if a_rank == 2 && b_rank == 2 {
            let mut out = vec![0.0f32; m * n];
            matmul_2d_slice(a_slice, b_slice, &mut out, m, k, n);
            return Ok(Storage::from_vec(out));
        }

        // Batched N-D matmul with broadcasting on leading batch dimensions
        let out_dims = out_shape.dims();
        let batch_dims = &out_dims[..out_dims.len() - 2];
        let batch_shape = Shape::new(batch_dims.to_vec());
        let batch_count = batch_shape.numel();

        let a_batch_shape = Shape::new(a_dims[..a_rank - 2].to_vec());
        let b_batch_shape = Shape::new(b_dims[..b_rank - 2].to_vec());
        let a_batch_strides =
            a_batch_shape.broadcast_strides(&a_batch_shape.contiguous_strides(), &batch_shape)?;
        let b_batch_strides =
            b_batch_shape.broadcast_strides(&b_batch_shape.contiguous_strides(), &batch_shape)?;

        let a_mat_size = m * k;
        let b_mat_size = k * n;
        let c_mat_size = m * n;
        let mut out = vec![0.0f32; batch_count * c_mat_size];

        out.par_chunks_mut(c_mat_size)
            .enumerate()
            .for_each(|(b_idx, c_mat)| {
                let mut rem = b_idx;
                let mut a_b = 0usize;
                let mut b_b = 0usize;
                for d in (0..batch_dims.len()).rev() {
                    let coord = rem % batch_dims[d];
                    rem /= batch_dims[d];
                    a_b += coord * a_batch_strides[d];
                    b_b += coord * b_batch_strides[d];
                }
                let a_off = a_b * a_mat_size;
                let b_off = b_b * b_mat_size;
                matmul_2d_slice(
                    &a_slice[a_off..a_off + a_mat_size],
                    &b_slice[b_off..b_off + b_mat_size],
                    c_mat,
                    m,
                    k,
                    n,
                );
            });

        Ok(Storage::from_vec(out))
    }

    fn reduce(
        &self,
        op: ReduceOp,
        a: &TensorView<'_>,
        axes: &[usize],
        out_shape: &Shape,
    ) -> Result<Storage> {
        let in_dims = a.shape.dims();
        let in_rank = in_dims.len();
        let in_n = a.numel();

        let contig = if a.is_contiguous() {
            None
        } else {
            Some(to_contiguous_vec(a)?)
        };
        let data = match &contig {
            Some(v) => v.as_slice(),
            None => &a.storage.cpu_slice()?[..in_n],
        };

        // Full reduction to scalar
        if axes.len() == in_rank {
            let val = match op {
                ReduceOp::Sum => data.iter().copied().sum::<f32>(),
                ReduceOp::Mean => data.iter().copied().sum::<f32>() / (in_n as f32),
                ReduceOp::Max => data.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                ReduceOp::Min => data.iter().copied().fold(f32::INFINITY, f32::min),
            };
            return Ok(Storage::from_vec(vec![val]));
        }

        let mut is_reduced = vec![false; in_rank];
        let mut reduce_count = 1usize;
        for &ax in axes {
            if !is_reduced[ax] {
                is_reduced[ax] = true;
                reduce_count *= in_dims[ax];
            }
        }

        // Map each kept axis to its stride in the compact output buffer
        let mut kept_dims = Vec::new();
        for d in 0..in_rank {
            if !is_reduced[d] {
                kept_dims.push(in_dims[d]);
            }
        }
        let compact_shape = Shape::new(kept_dims);
        let compact_strides = compact_shape.contiguous_strides();
        let out_n = out_shape.numel();

        let init_val = match op {
            ReduceOp::Sum | ReduceOp::Mean => 0.0f32,
            ReduceOp::Max => f32::NEG_INFINITY,
            ReduceOp::Min => f32::INFINITY,
        };
        let mut out = vec![init_val; out_n];

        let mut axis_to_out_stride = vec![0usize; in_rank];
        let mut k = 0;
        for d in 0..in_rank {
            if !is_reduced[d] {
                axis_to_out_stride[d] = compact_strides[k];
                k += 1;
            }
        }

        let mut coords = vec![0usize; in_rank];
        for &val in data {
            let mut out_idx = 0usize;
            for d in 0..in_rank {
                if !is_reduced[d] {
                    out_idx += coords[d] * axis_to_out_stride[d];
                }
            }
            match op {
                ReduceOp::Sum | ReduceOp::Mean => out[out_idx] += val,
                ReduceOp::Max => {
                    if val > out[out_idx] {
                        out[out_idx] = val;
                    }
                }
                ReduceOp::Min => {
                    if val < out[out_idx] {
                        out[out_idx] = val;
                    }
                }
            }
            for d in (0..in_rank).rev() {
                coords[d] += 1;
                if coords[d] < in_dims[d] {
                    break;
                }
                coords[d] = 0;
            }
        }

        if op == ReduceOp::Mean {
            let inv = 1.0 / (reduce_count as f32);
            for v in &mut out {
                *v *= inv;
            }
        }

        Ok(Storage::from_vec(out))
    }

    fn argmax(&self, a: &TensorView<'_>, axis: usize) -> Result<(Vec<usize>, Shape)> {
        let dims = a.shape.dims();
        let rank = dims.len();
        if axis >= rank {
            return Err(TfError::InvalidAxis {
                axis: axis as isize,
                rank,
            });
        }
        let contig = to_contiguous_vec(a)?;
        let outer: usize = dims[..axis].iter().product();
        let axis_len = dims[axis];
        let inner: usize = dims[axis + 1..].iter().product();

        let mut out_dims = Vec::with_capacity(rank - 1);
        out_dims.extend_from_slice(&dims[..axis]);
        out_dims.extend_from_slice(&dims[axis + 1..]);
        let out_shape = Shape::new(out_dims);

        let mut indices = vec![0usize; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for k in 0..axis_len {
                    let v = contig[(o * axis_len + k) * inner + i];
                    if v > best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                indices[o * inner + i] = best_idx;
            }
        }
        Ok((indices, out_shape))
    }

    fn conv2d_nhwc(
        &self,
        input: &TensorView<'_>,
        kernel: &TensorView<'_>,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Storage, Shape)> {
        let in_d = input.shape.dims();
        let k_d = kernel.shape.dims();
        if in_d.len() != 4 || k_d.len() != 4 {
            return Err(TfError::InvalidArgument(format!(
                "conv2d expects 4D NHWC input and 4D HWIO kernel, got {:?} and {:?}",
                in_d, k_d
            )));
        }
        let (n, h, w, c_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (kh, kw, kc_in, c_out) = (k_d[0], k_d[1], k_d[2], k_d[3]);
        if c_in == 0 || c_out == 0 {
            return Err(TfError::InvalidArgument(
                "conv2d channels must be positive".into(),
            ));
        }
        if c_in != kc_in {
            return Err(TfError::ShapeMismatch {
                expected: vec![c_in],
                actual: vec![kc_in],
            });
        }
        let (sh, sw) = (strides[0], strides[1]);
        let (out_h, pad_h) = compute_pad_and_out(h, kh, sh, padding)?;
        let (out_w, pad_w) = compute_pad_and_out(w, kw, sw, padding)?;
        if out_h == 0 || out_w == 0 {
            return Err(TfError::InvalidArgument(
                "conv2d output spatial dimensions would be zero".into(),
            ));
        }

        let in_vec = to_contiguous_vec(input)?;
        let k_vec = to_contiguous_vec(kernel)?;
        let out_shape = Shape::new(vec![n, out_h, out_w, c_out]);
        let mut out = vec![0.0f32; out_shape.numel()];

        let batch_out_size = out_h * out_w * c_out;
        let batch_in_size = h * w * c_in;

        out.par_chunks_mut(batch_out_size)
            .enumerate()
            .for_each(|(b, out_b)| {
                let in_b = &in_vec[b * batch_in_size..(b + 1) * batch_in_size];
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let out_px =
                            &mut out_b[(oh * out_w + ow) * c_out..(oh * out_w + ow + 1) * c_out];
                        for fh in 0..kh {
                            let ih_signed = (oh * sh + fh) as isize - pad_h as isize;
                            if ih_signed < 0 || ih_signed >= h as isize {
                                continue;
                            }
                            let ih = ih_signed as usize;
                            for fw in 0..kw {
                                let iw_signed = (ow * sw + fw) as isize - pad_w as isize;
                                if iw_signed < 0 || iw_signed >= w as isize {
                                    continue;
                                }
                                let iw = iw_signed as usize;
                                let in_px = &in_b[(ih * w + iw) * c_in..(ih * w + iw + 1) * c_in];
                                let k_base = (fh * kw + fw) * c_in * c_out;
                                for ci in 0..c_in {
                                    let xv = in_px[ci];
                                    let k_row =
                                        &k_vec[k_base + ci * c_out..k_base + (ci + 1) * c_out];
                                    for co in 0..c_out {
                                        out_px[co] += xv * k_row[co];
                                    }
                                }
                            }
                        }
                    }
                }
            });

        Ok((Storage::from_vec(out), out_shape))
    }

    fn conv2d_nhwc_backward_input(
        &self,
        grad_out: &TensorView<'_>,
        kernel: &TensorView<'_>,
        input_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Storage> {
        let in_d = input_shape.dims();
        let k_d = kernel.shape.dims();
        let g_d = grad_out.shape.dims();
        let (_n, h, w, c_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (kh, kw, _, c_out) = (k_d[0], k_d[1], k_d[2], k_d[3]);
        let (out_h, out_w) = (g_d[1], g_d[2]);
        let (sh, sw) = (strides[0], strides[1]);
        let (_, pad_h) = compute_pad_and_out(h, kh, sh, padding)?;
        let (_, pad_w) = compute_pad_and_out(w, kw, sw, padding)?;

        let g_vec = to_contiguous_vec(grad_out)?;
        let k_vec = to_contiguous_vec(kernel)?;
        let mut grad_in = vec![0.0f32; input_shape.numel()];

        let batch_out_size = out_h * out_w * c_out;
        let batch_in_size = h * w * c_in;

        grad_in
            .par_chunks_mut(batch_in_size)
            .enumerate()
            .for_each(|(b, gin_b)| {
                let g_b = &g_vec[b * batch_out_size..(b + 1) * batch_out_size];
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let g_px = &g_b[(oh * out_w + ow) * c_out..(oh * out_w + ow + 1) * c_out];
                        for fh in 0..kh {
                            let ih_signed = (oh * sh + fh) as isize - pad_h as isize;
                            if ih_signed < 0 || ih_signed >= h as isize {
                                continue;
                            }
                            let ih = ih_signed as usize;
                            for fw in 0..kw {
                                let iw_signed = (ow * sw + fw) as isize - pad_w as isize;
                                if iw_signed < 0 || iw_signed >= w as isize {
                                    continue;
                                }
                                let iw = iw_signed as usize;
                                let gin_px =
                                    &mut gin_b[(ih * w + iw) * c_in..(ih * w + iw + 1) * c_in];
                                let k_base = (fh * kw + fw) * c_in * c_out;
                                for ci in 0..c_in {
                                    let k_row =
                                        &k_vec[k_base + ci * c_out..k_base + (ci + 1) * c_out];
                                    let mut acc = 0.0f32;
                                    for co in 0..c_out {
                                        acc += g_px[co] * k_row[co];
                                    }
                                    gin_px[ci] += acc;
                                }
                            }
                        }
                    }
                }
            });

        Ok(Storage::from_vec(grad_in))
    }

    fn conv2d_nhwc_backward_kernel(
        &self,
        input: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        kernel_shape: &Shape,
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<Storage> {
        let in_d = input.shape.dims();
        let k_d = kernel_shape.dims();
        let g_d = grad_out.shape.dims();
        let (n, h, w, c_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (kh, kw, _, c_out) = (k_d[0], k_d[1], k_d[2], k_d[3]);
        let (out_h, out_w) = (g_d[1], g_d[2]);
        let (sh, sw) = (strides[0], strides[1]);
        let (_, pad_h) = compute_pad_and_out(h, kh, sh, padding)?;
        let (_, pad_w) = compute_pad_and_out(w, kw, sw, padding)?;

        let in_vec = to_contiguous_vec(input)?;
        let g_vec = to_contiguous_vec(grad_out)?;
        let mut grad_k = vec![0.0f32; kernel_shape.numel()];

        let batch_out_size = out_h * out_w * c_out;
        let batch_in_size = h * w * c_in;

        for b in 0..n {
            let in_b = &in_vec[b * batch_in_size..(b + 1) * batch_in_size];
            let g_b = &g_vec[b * batch_out_size..(b + 1) * batch_out_size];
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let g_px = &g_b[(oh * out_w + ow) * c_out..(oh * out_w + ow + 1) * c_out];
                    for fh in 0..kh {
                        let ih_signed = (oh * sh + fh) as isize - pad_h as isize;
                        if ih_signed < 0 || ih_signed >= h as isize {
                            continue;
                        }
                        let ih = ih_signed as usize;
                        for fw in 0..kw {
                            let iw_signed = (ow * sw + fw) as isize - pad_w as isize;
                            if iw_signed < 0 || iw_signed >= w as isize {
                                continue;
                            }
                            let iw = iw_signed as usize;
                            let in_px = &in_b[(ih * w + iw) * c_in..(ih * w + iw + 1) * c_in];
                            let k_base = (fh * kw + fw) * c_in * c_out;
                            for ci in 0..c_in {
                                let xv = in_px[ci];
                                let gk_row =
                                    &mut grad_k[k_base + ci * c_out..k_base + (ci + 1) * c_out];
                                for co in 0..c_out {
                                    gk_row[co] += xv * g_px[co];
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(Storage::from_vec(grad_k))
    }

    fn max_pool2d_nhwc(
        &self,
        input: &TensorView<'_>,
        pool_size: [usize; 2],
        strides: [usize; 2],
        padding: Padding,
    ) -> Result<(Storage, Shape, Vec<usize>)> {
        let in_d = input.shape.dims();
        if in_d.len() != 4 {
            return Err(TfError::InvalidArgument(format!(
                "max_pool2d expects 4D NHWC input, got {:?}",
                in_d
            )));
        }
        let (n, h, w, c) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (ph, pw) = (pool_size[0], pool_size[1]);
        let (sh, sw) = (strides[0], strides[1]);
        let (out_h, pad_h) = compute_pad_and_out(h, ph, sh, padding)?;
        let (out_w, pad_w) = compute_pad_and_out(w, pw, sw, padding)?;

        let in_vec = to_contiguous_vec(input)?;
        let out_shape = Shape::new(vec![n, out_h, out_w, c]);
        let out_n = out_shape.numel();
        let mut out = vec![f32::NEG_INFINITY; out_n];
        let mut argmax = vec![0usize; out_n];

        for b in 0..n {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    for ch in 0..c {
                        let out_idx = ((b * out_h + oh) * out_w + ow) * c + ch;
                        let mut best_v = f32::NEG_INFINITY;
                        let mut best_i = 0usize;
                        for kh in 0..ph {
                            let ih_s = (oh * sh + kh) as isize - pad_h as isize;
                            if ih_s < 0 || ih_s >= h as isize {
                                continue;
                            }
                            let ih = ih_s as usize;
                            for kw in 0..pw {
                                let iw_s = (ow * sw + kw) as isize - pad_w as isize;
                                if iw_s < 0 || iw_s >= w as isize {
                                    continue;
                                }
                                let iw = iw_s as usize;
                                let in_idx = ((b * h + ih) * w + iw) * c + ch;
                                let v = in_vec[in_idx];
                                if v > best_v {
                                    best_v = v;
                                    best_i = in_idx;
                                }
                            }
                        }
                        out[out_idx] = best_v;
                        argmax[out_idx] = best_i;
                    }
                }
            }
        }

        Ok((Storage::from_vec(out), out_shape, argmax))
    }

    fn max_pool2d_nhwc_backward(
        &self,
        grad_out: &TensorView<'_>,
        argmax_indices: &[usize],
        input_shape: &Shape,
    ) -> Result<Storage> {
        let g_vec = to_contiguous_vec(grad_out)?;
        let mut grad_in = vec![0.0f32; input_shape.numel()];
        for (&g, &idx) in g_vec.iter().zip(argmax_indices.iter()) {
            grad_in[idx] += g;
        }
        Ok(Storage::from_vec(grad_in))
    }
}
