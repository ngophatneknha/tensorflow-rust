use crate::{
    check, classes, finite, most_likely, paired, preprocessing::StandardScaler, width, Result, Row,
};

/// Independent Gaussian likelihoods. Add 1e-9 times the largest feature
/// variance to each conditional variance for numerical stability.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct GaussianNB {
    labels: Vec<usize>,
    means: Vec<Row>,
    vars: Vec<Row>,
    log_priors: Row,
}

impl GaussianNB {
    pub fn fit(x: &[Row], y: &[usize]) -> Result<Self> {
        paired(x, y)?;
        let p = width(x)?;
        let (labels, codes) = classes(y);
        let mut means = vec![vec![0.; p]; labels.len()];
        let mut vars = means.clone();
        let mut counts = vec![0.; labels.len()];
        let mut global = vec![0.; p];
        let scaler = StandardScaler::fit(x)?;
        for (row, c) in x.iter().zip(codes) {
            counts[c] += 1.;
            for (j, &v) in row.iter().enumerate() {
                let delta = v - means[c][j];
                means[c][j] = finite(means[c][j] + delta / counts[c])?;
                vars[c][j] += delta * (v - means[c][j]);
                global[j] += (v - scaler.mean()[j]).powi(2);
            }
        }
        let max = global.into_iter().fold(0., f64::max) / x.len() as f64;
        let eps = if max == 0. {
            1e-9
        } else {
            (1e-9 * max).max(f64::MIN_POSITIVE)
        };
        for (row, &n) in vars.iter_mut().zip(&counts) {
            for v in row {
                *v = finite(*v / n)?.max(0.) + eps;
                finite(*v)?;
            }
        }
        let log_priors = counts.iter().map(|n| (n / x.len() as f64).ln()).collect();
        Ok(Self {
            labels,
            means,
            vars,
            log_priors,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.means[0].len())?;
        x.iter()
            .map(|row| {
                let mut logp = self.log_priors.clone();
                for (i, v) in logp.iter_mut().enumerate() {
                    for (j, &xj) in row.iter().enumerate() {
                        let var = self.vars[i][j];
                        *v -= 0.5 * (var.ln() + (xj - self.means[i][j]).powi(2) / var);
                    }
                    finite(*v)?;
                }
                let max = logp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.;
                for v in &mut logp {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                for v in &mut logp {
                    *v /= sum;
                }
                Ok(logp)
            })
            .collect()
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|p| most_likely(&self.labels, p))
            .collect())
    }
}
use crate::persistence::{checked_model, labels_ok, matrix, require, vector};
checked_model!(GaussianNB, |m| {
    let k = m.labels.len();
    let p = m.means.first().map_or(0, Vec::len);
    require(
        labels_ok(&m.labels, 1)
            && matrix(&m.means, k, p)
            && matrix(&m.vars, k, p)
            && m.vars.iter().flatten().all(|&v| v > 0.)
            && vector(&m.log_priors, k)
            && (m.log_priors.iter().map(|v| v.exp()).sum::<f64>() - 1.).abs() < 1e-8,
    )?;
    Ok(p)
});
