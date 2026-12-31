//! Ordinary and L2-regularized least squares via incremental QR factorization.
use crate::{check, finite, invalid, paired, preprocessing::StandardScaler, width, Result, Row};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct LinearRegression {
    coefficients: Row,
    intercept: f64,
}

impl LinearRegression {
    /// Fit a single continuous target with an unpenalized intercept.
    pub fn fit(x: &[Row], y: &[f64]) -> Result<Self> {
        Self::ridge(x, y, 0.)
    }

    /// Minimize squared residuals plus alpha times the squared coefficient norm.
    /// Givens rotations avoid forming the normal equations.
    pub fn ridge(x: &[Row], y: &[f64], alpha: f64) -> Result<Self> {
        paired(x, y)?;
        let p = width(x)?;
        if alpha < 0. || !alpha.is_finite() {
            return Err(invalid("alpha must be finite and nonnegative"));
        }
        if alpha == 0. && x.len() <= p {
            return Err(invalid(
                "least squares needs more rows than features, try ridge",
            ));
        }
        let scaler = StandardScaler::fit(x)?;
        let mean = scaler.mean();
        let mut ym = 0.;
        for (i, &v) in y.iter().enumerate() {
            ym = finite(ym + (v - ym) / (i + 1) as f64)?;
        }
        let mut r = vec![vec![0.; p + 1]; p];
        for (j, row) in r.iter_mut().enumerate() {
            row[j] = alpha.sqrt();
        }
        for (input, &target) in x.iter().zip(y) {
            let mut new = input.iter().zip(mean).map(|(v, m)| v - m).collect::<Row>();
            new.push(target - ym);
            for (j, row) in r.iter_mut().enumerate() {
                if new[j] == 0. {
                    continue;
                }
                let norm = finite(row[j].hypot(new[j]))?;
                let (c, s) = (row[j] / norm, new[j] / norm);
                row[j] = norm;
                for k in j + 1..=p {
                    (row[k], new[k]) = (
                        finite(c * row[k] + s * new[k])?,
                        finite(c * new[k] - s * row[k])?,
                    );
                }
            }
        }
        let largest = r
            .iter()
            .enumerate()
            .map(|(j, row)| row[j])
            .fold(0., f64::max);
        let cutoff = largest * f64::EPSILON * x.len().max(p) as f64;
        let mut coefficients = vec![0.; p];
        for j in (0..p).rev() {
            if r[j][j] <= cutoff {
                return Err(invalid(
                    "rank deficient matrix, remove redundant columns or increase ridge alpha",
                ));
            }
            let residual = r[j][p] - dot(&r[j][j + 1..p], &coefficients[j + 1..]);
            coefficients[j] = finite(residual / r[j][j])?;
        }
        let intercept = finite(ym - dot(mean, &coefficients))?;
        Ok(Self {
            coefficients,
            intercept,
        })
    }
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
    pub fn predict(&self, x: &[Row]) -> Result<Row> {
        check(x, self.coefficients.len())?;
        x.iter()
            .map(|row| finite(self.intercept + dot(&self.coefficients, row)))
            .collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
use crate::persistence::{checked_model, require, vector};
checked_model!(LinearRegression, |m| {
    let p = m.coefficients.len();
    require(vector(&m.coefficients, p) && m.intercept.is_finite())?;
    Ok(p)
});
