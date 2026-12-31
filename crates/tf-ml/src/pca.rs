//! Centered principal component analysis via thin singular value decomposition.
use crate::{check, finite, invalid, width, Result, Row};
use nalgebra::{linalg::SVD, DMatrix};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Pca {
    mean: Row,
    components: Vec<Row>,
    variance: Row,
    ratios: Row,
}

impl Pca {
    /// Fit on training data only. Centering is included, scaling is optional upstream.
    pub fn fit(x: &[Row], k: usize) -> Result<Self> {
        let p = width(x)?;
        if x.len() < 2 || k == 0 || k > p.min(x.len()) {
            return Err(invalid(
                "PCA requires at least two samples and 1..=min(rows, columns) components",
            ));
        }
        let mut mean = vec![0.; p];
        for (i, row) in x.iter().enumerate() {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m = finite(*m + (v - *m) / (i + 1) as f64)?;
            }
        }
        let centered = DMatrix::from_fn(x.len(), p, |i, j| x[i][j] - mean[j]);
        if centered.iter().any(|v| !v.is_finite()) {
            return Err(invalid("PCA centering overflow"));
        }
        let svd = SVD::try_new(centered, false, true, 5. * f64::EPSILON, 10_000)
            .ok_or_else(|| invalid("PCA SVD did not converge"))?;
        let vt = svd
            .v_t
            .ok_or_else(|| invalid("PCA missing right singular vectors"))?;
        let variances = svd
            .singular_values
            .iter()
            .map(|v| finite((v / ((x.len() - 1) as f64).sqrt()).powi(2)))
            .collect::<Result<Row>>()?;
        let total = finite(variances.iter().sum())?;
        if total == 0. {
            return Err(invalid("PCA requires nonzero variance"));
        }
        let variance = variances[..k].to_vec();
        let ratios = variance.iter().map(|v| v / total).collect();
        let mut components = Vec::with_capacity(k);
        for i in 0..k {
            let mut axis = vt.row(i).iter().copied().collect::<Row>();
            // Choose a reproducible sign when the leading loading is unique.
            let pivot = axis
                .iter()
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap();
            if *pivot < 0. {
                for a in &mut axis {
                    *a = -*a;
                }
            }
            components.push(axis);
        }
        check(&components, p)?;
        Ok(Self {
            mean,
            components,
            variance,
            ratios,
        })
    }
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }
    pub fn components(&self) -> &[Row] {
        &self.components
    }
    pub fn explained_variance(&self) -> &[f64] {
        &self.variance
    }
    pub fn explained_variance_ratio(&self) -> &[f64] {
        &self.ratios
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.mean.len())?;
        x.iter()
            .map(|row| {
                self.components
                    .iter()
                    .map(|axis| {
                        finite(
                            axis.iter()
                                .zip(row)
                                .zip(&self.mean)
                                .map(|((w, v), m)| w * (v - m))
                                .sum(),
                        )
                    })
                    .collect()
            })
            .collect()
    }
    pub fn inverse_transform(&self, z: &[Row]) -> Result<Vec<Row>> {
        check(z, self.components.len())?;
        z.iter()
            .map(|row| {
                let mut out = self.mean.clone();
                for (&v, axis) in row.iter().zip(&self.components) {
                    for (a, w) in out.iter_mut().zip(axis) {
                        *a = finite(*a + v * w)?;
                    }
                }
                Ok(out)
            })
            .collect()
    }
}
use crate::persistence::{checked_model, matrix, require, vector};
checked_model!(Pca, |m| {
    let p = m.mean.len();
    let k = m.components.len();
    require(
        k <= p
            && vector(&m.mean, p)
            && matrix(&m.components, k, p)
            && vector(&m.variance, k)
            && vector(&m.ratios, k)
            && m.components
                .iter()
                .all(|axis| (axis.iter().map(|v| v * v).sum::<f64>() - 1.).abs() <= 1e-8)
            && m.variance[0] > 0.
            && m.ratios[0] > 0.
            && m.variance.windows(2).all(|w| w[0] >= w[1])
            && m.variance
                .iter()
                .zip(&m.ratios)
                .all(|(&v, &r)| v >= 0. && (v / m.variance[0] * m.ratios[0] - r).abs() <= 1e-8)
            && m.ratios.iter().all(|&v| v >= 0.)
            && m.ratios.iter().sum::<f64>() <= 1. + 1e-8,
    )?;
    Ok(p)
});
