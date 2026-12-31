use crate::error::{Result, TfError};
use crate::shape::Shape;
use crate::tensor::Tensor;

/// NumPy / TensorFlow fancy indexing specification for a single axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceArg {
    /// Select entire axis (`:`).
    Full,
    /// Select single index along axis (drops that dimension; supports negative indices).
    Index(isize),
    /// Strided slice `start:stop:step` (supports negative bounds and negative `step` like `::-1`).
    Range {
        start: Option<isize>,
        stop: Option<isize>,
        step: isize,
    },
    /// Insert a new axis of size 1 (`None` / `tf.newaxis`).
    NewAxis,
    /// Expand to as many `Full` axes as needed (`...`).
    Ellipsis,
}

impl SliceArg {
    pub fn range(start: Option<isize>, stop: Option<isize>, step: isize) -> Self {
        SliceArg::Range { start, stop, step }
    }
}

/// Resolve `start:stop:step` for a dimension of length `dim` using Python/NumPy semantics.
fn resolve_range(
    start: Option<isize>,
    stop: Option<isize>,
    step: isize,
    dim: usize,
) -> Result<Vec<usize>> {
    if step == 0 {
        return Err(TfError::InvalidArgument("slice step cannot be zero".into()));
    }
    let d = dim as isize;
    let mut indices = Vec::new();
    if step > 0 {
        let s = match start {
            None => 0,
            Some(v) => {
                let norm = if v < 0 { v + d } else { v };
                norm.clamp(0, d)
            }
        };
        let e = match stop {
            None => d,
            Some(v) => {
                let norm = if v < 0 { v + d } else { v };
                norm.clamp(0, d)
            }
        };
        let mut cur = s;
        while cur < e {
            indices.push(cur as usize);
            cur += step;
        }
    } else {
        let s = match start {
            None => d - 1,
            Some(v) => {
                let norm = if v < 0 { v + d } else { v };
                norm.clamp(-1, d - 1)
            }
        };
        let e = match stop {
            None => -1,
            Some(v) => {
                let norm = if v < 0 { v + d } else { v };
                norm.clamp(-1, d - 1)
            }
        };
        let mut cur = s;
        while cur > e {
            indices.push(cur as usize);
            cur += step;
        }
    }
    Ok(indices)
}

impl Tensor {
    /// NumPy / TensorFlow fancy slicing (`t[1:4, :, ::-1, None]`, `t[..., -1]`, etc.).
    ///
    /// Preserves exact `DType` across all 8 types (`F16`, `BF16`, `F32`, `F64`, `I32`, `I64`, `U8`, `Bool`).
    pub fn slice(&self, specs: &[SliceArg]) -> Result<Tensor> {
        let (out_shape, phys_indices) =
            Self::slice_indices(self.shape(), self.strides(), self.offset(), specs)?;
        let new_storage = self.storage().gather_indices(&phys_indices);
        Ok(Tensor::from_parts(
            new_storage,
            out_shape,
            self.dtype(),
            self.device(),
        ))
    }

    /// Adjoint of slicing. Resolve indices in logical row-major order, even
    /// when the original input was a permuted or broadcast view.
    pub fn slice_scatter(&self, shape: &Shape, specs: &[SliceArg]) -> Result<Self> {
        let (expected, indices) =
            Self::slice_indices(shape, &shape.contiguous_strides(), 0, specs)?;
        if self.shape() != &expected {
            return Err(TfError::ShapeMismatch {
                expected: expected.dims().to_vec(),
                actual: self.dims().to_vec(),
            });
        }
        // A basic slice visits each logical element at most once.
        if self.dtype() == crate::DType::F64 {
            let mut data = vec![0.0; shape.numel()];
            for (i, value) in indices.into_iter().zip(self.to_vec_f64()?) {
                data[i] = value;
            }
            return Self::from_vec_f64(data, shape.clone());
        }
        if !self.dtype().is_floating() {
            return Err(TfError::InvalidArgument(
                "slice_scatter requires floating point data".into(),
            ));
        }
        let mut data = vec![0.0; shape.numel()];
        for (i, value) in indices.into_iter().zip(self.to_vec()?) {
            data[i] = value;
        }
        Ok(Self::from_vec(data, shape.clone())?.cast(self.dtype()))
    }

    fn slice_indices(
        shape: &Shape,
        strides: &[usize],
        offset: usize,
        specs: &[SliceArg],
    ) -> Result<(Shape, Vec<usize>)> {
        let rank = shape.rank();

        // Validate at most one Ellipsis and count axes consumed
        let ellipsis_count = specs
            .iter()
            .filter(|s| matches!(s, SliceArg::Ellipsis))
            .count();
        if ellipsis_count > 1 {
            return Err(TfError::InvalidArgument(
                "an index can only have a single ellipsis ('...')".into(),
            ));
        }
        let consumed_axes = specs
            .iter()
            .filter(|s| !matches!(s, SliceArg::NewAxis | SliceArg::Ellipsis))
            .count();
        if consumed_axes > rank {
            return Err(TfError::InvalidArgument(format!(
                "too many indices ({consumed_axes}) for tensor of rank {rank}"
            )));
        }
        let fill_full = rank - consumed_axes;

        // Expand Ellipsis and trailing implicit Full specs
        let mut expanded = Vec::with_capacity(specs.len() + fill_full);
        let mut had_ellipsis = false;
        for &sp in specs {
            if matches!(sp, SliceArg::Ellipsis) {
                had_ellipsis = true;
                for _ in 0..fill_full {
                    expanded.push(SliceArg::Full);
                }
            } else {
                expanded.push(sp);
            }
        }
        if !had_ellipsis {
            for _ in 0..fill_full {
                expanded.push(SliceArg::Full);
            }
        }

        // Build per-output-axis index lists and input-axis mapping
        let mut in_axis = 0usize;
        let mut out_dims: Vec<usize> = Vec::new();
        // Each entry: (optional_input_axis, list_of_coords_along_that_input_axis)
        // Dropped Index axes contribute a fixed offset directly.
        let mut base_offset = offset;
        let mut axis_maps: Vec<(Option<usize>, Vec<usize>)> = Vec::new();

        for sp in expanded {
            match sp {
                SliceArg::NewAxis => {
                    out_dims.push(1);
                    axis_maps.push((None, vec![0]));
                }
                SliceArg::Full => {
                    let dim = shape.dims()[in_axis];
                    out_dims.push(dim);
                    axis_maps.push((Some(in_axis), (0..dim).collect()));
                    in_axis += 1;
                }
                SliceArg::Index(idx) => {
                    let dim = shape.dims()[in_axis];
                    let norm = if idx < 0 { idx + dim as isize } else { idx };
                    if norm < 0 || norm >= dim as isize {
                        return Err(TfError::IndexOutOfBounds {
                            index: idx.unsigned_abs(),
                            dim,
                        });
                    }
                    base_offset += (norm as usize) * strides[in_axis];
                    in_axis += 1;
                }
                SliceArg::Range { start, stop, step } => {
                    let dim = shape.dims()[in_axis];
                    let coords = resolve_range(start, stop, step, dim)?;
                    out_dims.push(coords.len());
                    axis_maps.push((Some(in_axis), coords));
                    in_axis += 1;
                }
                SliceArg::Ellipsis => unreachable!(),
            }
        }

        let out_shape = Shape::new(out_dims);
        let out_n = out_shape.numel();
        let out_rank = out_shape.rank();

        let mut phys_indices = Vec::with_capacity(out_n);
        if out_n > 0 {
            if out_rank == 0 {
                phys_indices.push(base_offset);
            } else {
                let mut coords = vec![0usize; out_rank];
                for _ in 0..out_n {
                    let mut phys = base_offset;
                    for d in 0..out_rank {
                        if let Some(src_ax) = axis_maps[d].0 {
                            phys += axis_maps[d].1[coords[d]] * strides[src_ax];
                        }
                    }
                    phys_indices.push(phys);
                    for d in (0..out_rank).rev() {
                        coords[d] += 1;
                        if coords[d] < out_shape.dims()[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
            }
        }

        Ok((out_shape, phys_indices))
    }

    /// Select elements/slices where `mask` is non-zero / true (`tf.boolean_mask`).
    ///
    /// If `self` has shape `[D0, ..., Dk, R0, ...]` and `mask` has shape `[D0, ..., Dk]`,
    /// returns a tensor of shape `[M, R0, ...]` where `M` is the count of true entries in `mask`.
    pub fn boolean_mask(&self, mask: &Tensor) -> Result<Tensor> {
        let m_rank = mask.rank();
        if m_rank == 0 || m_rank > self.rank() {
            return Err(TfError::ShapeMismatch {
                expected: self.dims().to_vec(),
                actual: mask.dims().to_vec(),
            });
        }
        if &self.dims()[..m_rank] != mask.dims() {
            return Err(TfError::ShapeMismatch {
                expected: self.dims()[..m_rank].to_vec(),
                actual: mask.dims().to_vec(),
            });
        }

        let mask_contig = mask.contiguous()?;
        let mask_bools: Vec<bool> = mask_contig.to_vec_bool()?;
        let self_contig = self.contiguous()?;
        let inner_size: usize = self.dims()[m_rank..].iter().product();

        let mut phys_indices = Vec::new();
        let mut selected = 0usize;
        for (i, &keep) in mask_bools.iter().enumerate() {
            if keep {
                selected += 1;
                let base = i * inner_size;
                for j in 0..inner_size {
                    phys_indices.push(base + j);
                }
            }
        }

        let mut out_dims = vec![selected];
        out_dims.extend_from_slice(&self.dims()[m_rank..]);
        let new_storage = self_contig.storage().gather_indices(&phys_indices);
        Ok(Tensor::from_parts(
            new_storage,
            Shape::new(out_dims),
            self.dtype(),
            self.device(),
        ))
    }
}
