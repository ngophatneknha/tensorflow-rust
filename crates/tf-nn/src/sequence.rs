//! Shared shape checks for batch-first sequence layers.
use tf_autograd::TrackedTensor;
use tf_core::{DType, Result, TfError};

pub(crate) fn invalid(message: &str) -> TfError {
    TfError::InvalidArgument(message.into())
}

pub(crate) fn matrix(rows: usize, cols: usize) -> Result<()> {
    if rows == 0 || cols == 0 || rows.saturating_mul(cols) > isize::MAX as usize / 4 {
        return Err(invalid("expected positive, representable layer dimensions"));
    }
    Ok(())
}

pub(crate) fn sequence(x: &TrackedTensor, width: usize) -> Result<(usize, usize)> {
    match x.dims() {
        &[b, t, d] if b > 0 && t > 0 && d == width && x.dtype() == DType::F32 => Ok((b, t)),
        _ => Err(invalid("expected nonempty f32 [batch, time, input_width]")),
    }
}
pub(crate) fn lengths_ok(lengths: Option<&[usize]>, batch: usize, time: usize) -> Result<()> {
    if lengths.is_some_and(|l| l.len() != batch || l.iter().any(|&n| n > time)) {
        return Err(invalid("expected one valid prefix length per sample"));
    }
    Ok(())
}
