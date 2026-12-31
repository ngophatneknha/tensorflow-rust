//! Safe SIMD multiplication of contiguous row-major tiles.
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

/// Runtime-selected f32 vector width (1 for scalar).
pub fn simd_lanes() -> usize {
    struct Width;
    impl WithSimd for Width {
        type Output = usize;
        fn with_simd<S: Simd>(self, _: S) -> usize {
            S::F32_LANES
        }
    }
    Arch::new().dispatch(Width)
}

struct Panel<'a> {
    a: &'a [f32],
    b: &'a [f32],
    packed: Option<&'a [f32]>,
    c: &'a mut [f32],
    k: usize,
    n: usize,
}
impl WithSimd for Panel<'_> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, s: S) {
        let Self {
            a,
            b,
            c,
            k,
            n,
            packed,
        } = self;
        let cols = 2 * S::F32_LANES;
        let end = n / cols * cols;
        // One B vector pair feeds four rows. Preserve scalar reduction order.
        for (rows, out) in a.chunks(4 * k).zip(c.chunks_mut(4 * n)) {
            let mut start = 0;
            if rows.len() == 4 * k {
                for j in (0..end).step_by(cols) {
                    let mut sums = [[s.splat_f32s(0.); 2]; 4];
                    let (panel, stride, offset) = match packed {
                        Some(p) => (&p[j * k..(j + cols) * k], cols, 0),
                        None => (b, n, j),
                    };
                    for (r, br) in panel.chunks_exact(stride).enumerate() {
                        let (v, _) = S::as_simd_f32s(&br[offset..offset + cols]);
                        for i in 0..4 {
                            let x = s.splat_f32s(rows[i * k + r]);
                            sums[i][0] = s.add_f32s(sums[i][0], s.mul_f32s(x, v[0]));
                            sums[i][1] = s.add_f32s(sums[i][1], s.mul_f32s(x, v[1]));
                        }
                    }
                    for (row, sum) in out.chunks_exact_mut(n).zip(sums) {
                        let (dst, _) = S::as_mut_simd_f32s(&mut row[j..j + cols]);
                        dst.copy_from_slice(&sum);
                    }
                }
                start = end;
            }
            if start < n {
                for (row, dst) in rows.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                    accumulate(row, b, &mut dst[start..], n, start);
                }
            }
        }
    }
}
#[inline(always)]
fn accumulate(row: &[f32], b: &[f32], out: &mut [f32], n: usize, start: usize) {
    for (&x, br) in row.iter().zip(b.chunks_exact(n)) {
        for (z, &y) in out.iter_mut().zip(&br[start..]) {
            *z += x * y;
        }
    }
}

/// The backend allocates a fresh zeroed output for each call.
pub(super) fn matmul_2d_slice(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if k == 0 || c.is_empty() {
        return;
    }
    let work = c.len().saturating_mul(k);
    if m < 4 || n < 8 || work < 4096 {
        for (row, dst) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
            accumulate(row, b, dst, n, 0);
        }
        return;
    }
    let arch = Arch::new();
    // Pack B once for large products. Each worker can then stream the
    // reduction axis without fetching a different page for every vector.
    let cols = simd_lanes() * 2;
    let packed = if m >= 128 && n >= 128 && b.len() >= 512 * 1024 {
        let mut panels = vec![0.; (n / cols) * cols * k];
        panels
            .par_chunks_mut(cols * k)
            .enumerate()
            .for_each(|(j, p)| {
                for (dst, row) in p.chunks_exact_mut(cols).zip(b.chunks_exact(n)) {
                    dst.copy_from_slice(&row[j * cols..(j + 1) * cols]);
                }
            });
        Some(panels)
    } else {
        None
    };
    let run = |a: &[f32], c: &mut [f32]| {
        arch.dispatch(Panel {
            a,
            b,
            c,
            k,
            n,
            packed: packed.as_deref(),
        })
    };
    if work >= 512 * 1024 && m >= 16 {
        a.par_chunks(8 * k)
            .zip(c.par_chunks_mut(8 * n))
            .for_each(|(x, y)| run(x, y));
    } else {
        run(a, c);
    }
}
