use crate::error::{Result, TfError};
use serde::{Deserialize, Serialize};
use std::fmt;

/// N-dimensional tensor shape with NumPy/TensorFlow broadcasting and stride utilities.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    pub fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    #[inline]
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Normalize a possibly negative axis (e.g. `-1` -> `rank - 1`).
    pub fn normalize_axis(&self, axis: isize) -> Result<usize> {
        let rank = self.rank() as isize;
        let norm = if axis < 0 { axis + rank } else { axis };
        if norm < 0 || norm >= rank {
            return Err(TfError::InvalidAxis {
                axis,
                rank: self.rank(),
            });
        }
        Ok(norm as usize)
    }

    /// Canonical axes shared by reductions and their adjoints.
    pub fn normalize_axes(&self, axes: &[isize]) -> Result<Vec<usize>> {
        let mut normalized = axes
            .iter()
            .map(|&axis| self.normalize_axis(axis))
            .collect::<Result<Vec<_>>>()?;
        normalized.sort_unstable();
        normalized.dedup();
        Ok(normalized)
    }

    /// Compute C-contiguous (row-major) strides for this shape.
    pub fn contiguous_strides(&self) -> Vec<usize> {
        let rank = self.dims.len();
        if rank == 0 {
            return Vec::new();
        }
        let mut strides = vec![1usize; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.dims[i + 1];
        }
        strides
    }

    /// Check if `strides` represent a C-contiguous layout for this shape.
    pub fn is_contiguous(&self, strides: &[usize]) -> bool {
        if self.dims.len() != strides.len() {
            return false;
        }
        let mut expected = 1usize;
        for (&dim, &stride) in self.dims.iter().rev().zip(strides.iter().rev()) {
            if dim == 0 {
                return true;
            }
            if dim > 1 && stride != expected {
                return false;
            }
            expected *= dim;
        }
        true
    }

    /// Resolve a target reshape specification where at most one entry may be `-1`.
    pub fn resolve_reshape(&self, target: &[isize]) -> Result<Shape> {
        let total = self.numel();
        let mut infer_idx: Option<usize> = None;
        let mut known_product: usize = 1;
        let mut out = Vec::with_capacity(target.len());

        for (i, &d) in target.iter().enumerate() {
            if d == -1 {
                if infer_idx.is_some() {
                    return Err(TfError::InvalidReshape {
                        numel: total,
                        target: target.to_vec(),
                    });
                }
                infer_idx = Some(i);
                out.push(0);
            } else if d < -1 {
                return Err(TfError::InvalidReshape {
                    numel: total,
                    target: target.to_vec(),
                });
            } else {
                let du = d as usize;
                known_product =
                    known_product
                        .checked_mul(du)
                        .ok_or_else(|| TfError::InvalidReshape {
                            numel: total,
                            target: target.to_vec(),
                        })?;
                out.push(du);
            }
        }

        if let Some(idx) = infer_idx {
            if total.checked_rem(known_product) != Some(0) {
                return Err(TfError::InvalidReshape {
                    numel: total,
                    target: target.to_vec(),
                });
            }
            out[idx] = total / known_product;
        } else if known_product != total {
            return Err(TfError::InvalidReshape {
                numel: total,
                target: target.to_vec(),
            });
        }

        Ok(Shape::new(out))
    }

    /// Compute the NumPy/TensorFlow broadcast shape of `self` and `other`.
    pub fn broadcast_with(&self, other: &Shape) -> Result<Shape> {
        let max_rank = self.rank().max(other.rank());
        let mut result = vec![0usize; max_rank];
        for i in 0..max_rank {
            let a = if i < self.rank() {
                self.dims[self.rank() - 1 - i]
            } else {
                1
            };
            let b = if i < other.rank() {
                other.dims[other.rank() - 1 - i]
            } else {
                1
            };
            if a == b {
                result[max_rank - 1 - i] = a;
            } else if a == 1 {
                result[max_rank - 1 - i] = b;
            } else if b == 1 {
                result[max_rank - 1 - i] = a;
            } else {
                return Err(TfError::BroadcastError {
                    lhs: self.dims.clone(),
                    rhs: other.dims.clone(),
                });
            }
        }
        Ok(Shape::new(result))
    }

    /// Compute broadcast strides for viewing a tensor of `self` (with `strides`)
    /// as `target` shape. Dimensions stretched from 1 get stride 0.
    pub fn broadcast_strides(&self, strides: &[usize], target: &Shape) -> Result<Vec<usize>> {
        if target.rank() < self.rank() {
            return Err(TfError::BroadcastError {
                lhs: self.dims.clone(),
                rhs: target.dims.clone(),
            });
        }
        let pad = target.rank() - self.rank();
        let mut out = vec![0usize; target.rank()];
        for i in 0..self.rank() {
            let src_dim = self.dims[i];
            let dst_dim = target.dims[pad + i];
            if src_dim == dst_dim {
                out[pad + i] = strides[i];
            } else if src_dim == 1 {
                out[pad + i] = 0;
            } else {
                return Err(TfError::BroadcastError {
                    lhs: self.dims.clone(),
                    rhs: target.dims.clone(),
                });
            }
        }
        Ok(out)
    }

    /// Convert flat row-major index into multi-dimensional coordinates.
    #[inline]
    pub fn unravel_index(&self, mut flat: usize, coords: &mut [usize]) {
        for i in (0..self.dims.len()).rev() {
            let d = self.dims[i];
            coords[i] = flat % d;
            flat /= d;
        }
    }
}

impl From<&[usize]> for Shape {
    fn from(s: &[usize]) -> Self {
        Shape::new(s.to_vec())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Shape::new(v)
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(arr: [usize; N]) -> Self {
        Shape::new(arr.to_vec())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(")?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, ")")
    }
}
