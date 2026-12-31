//! Euclidean clustering and diagonal-covariance Gaussian mixtures.
use crate::{
    check, finite, invalid,
    neighbors::squared_distance,
    persistence::{checked_model, matrix, require, vector},
    width, KMeans, Result, Row,
};

/// DBSCAN, including the point itself in min_samples. None denotes noise.
pub fn dbscan(x: &[Row], eps: f64, min_samples: usize) -> Result<Vec<Option<usize>>> {
    width(x)?;
    if !eps.is_finite() || eps <= 0. || min_samples == 0 {
        return Err(invalid("expected positive DBSCAN radius and minimum count"));
    }
    let neighbors = |i: usize| -> Result<Vec<usize>> {
        let mut rows = vec![];
        for (j, r) in x.iter().enumerate() {
            if squared_distance(&x[i], r)?.sqrt() <= eps {
                rows.push(j);
            }
        }
        Ok(rows)
    };
    let mut visited = vec![false; x.len()];
    let mut labels = vec![None; x.len()];
    let mut next = 0;
    for i in 0..x.len() {
        if std::mem::replace(&mut visited[i], true) {
            continue;
        }
        let adjacent = neighbors(i)?;
        if adjacent.len() < min_samples {
            continue;
        }
        let mut queue = vec![];
        labels[i] = Some(next);
        let mut expand = |rows: Vec<usize>, queue: &mut Vec<usize>| {
            for j in rows {
                if labels[j].is_none() {
                    labels[j] = Some(next);
                    queue.push(j);
                }
            }
        };
        expand(adjacent, &mut queue);
        while let Some(j) = queue.pop() {
            if std::mem::replace(&mut visited[j], true) {
                continue;
            }
            let near = neighbors(j)?;
            if near.len() >= min_samples {
                expand(near, &mut queue);
            }
        }
        next += 1;
    }
    Ok(labels)
}

#[derive(Clone, Copy, Debug)]
pub enum Linkage {
    Single,
    Complete,
    Average,
}
/// Bottom-up Euclidean clustering for small data. O(n²) memory and O(n³) time.
pub fn agglomerative(x: &[Row], k: usize, linkage: Linkage) -> Result<Vec<usize>> {
    width(x)?;
    let n = x.len();
    if k == 0 || k > n {
        return Err(invalid("invalid cluster count"));
    }
    if k == n {
        return Ok((0..n).collect());
    }
    if n > 8192 {
        return Err(invalid("dense linkage is limited to 8192 rows"));
    }
    let mut distance = vec![vec![0.; n]; n];
    for i in 0..n {
        for j in 0..i {
            let d = squared_distance(&x[i], &x[j])?.sqrt();
            distance[i][j] = d;
            distance[j][i] = d;
        }
    }
    let mut groups = (0..n).map(|i| vec![i]).collect::<Vec<_>>();
    let mut active = (0..n).collect::<Vec<_>>();
    while active.len() > k {
        let mut best = (f64::INFINITY, 0, 0);
        for (rank, &i) in active.iter().enumerate() {
            for (pos, &j) in active.iter().enumerate().skip(rank + 1) {
                if distance[i][j] < best.0 {
                    best = (distance[i][j], i, pos);
                }
            }
        }
        let (_, i, pos) = best;
        let j = active.remove(pos);
        let w = groups[i].len() as f64 / (groups[i].len() + groups[j].len()) as f64;
        for &h in &active {
            if h == i {
                continue;
            }
            let (a, b) = (distance[i][h], distance[j][h]);
            let d = match linkage {
                Linkage::Single => a.min(b),
                Linkage::Complete => a.max(b),
                Linkage::Average => w * a + (1. - w) * b,
            };
            distance[i][h] = d;
            distance[h][i] = d;
        }
        let moved = std::mem::take(&mut groups[j]);
        groups[i].extend(moved);
    }
    let mut labels = vec![0; n];
    for (label, i) in active.into_iter().enumerate() {
        for &j in &groups[i] {
            labels[j] = label;
        }
    }
    Ok(labels)
}

/// EM with seeded k-means initialization and diagonal variances floored at 1e-6.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct GaussianMixture {
    weights: Row,
    means: Vec<Row>,
    variances: Vec<Row>,
}
impl GaussianMixture {
    pub fn fit(x: &[Row], k: usize, seed: u64) -> Result<Self> {
        let init = KMeans::fit(x, k, seed)?;
        let p = x[0].len();
        let mut resp = vec![vec![0.; k]; x.len()];
        for (row, c) in resp.iter_mut().zip(init.predict(x)?) {
            row[c] = 1.;
        }
        let mut last = f64::NEG_INFINITY;
        for _ in 0..300 {
            let mut weights = vec![0.; k];
            let mut means = vec![vec![0.; p]; k];
            let mut variances = means.clone();
            for c in 0..k {
                let mass = finite(resp.iter().map(|r| r[c]).sum())?;
                if mass <= 0. {
                    return Err(invalid("empty mixture component"));
                }
                weights[c] = mass / x.len() as f64;
                for (r, t) in x.iter().zip(&resp) {
                    for (m, &v) in means[c].iter_mut().zip(r) {
                        *m = finite(*m + v * (t[c] / mass))?;
                    }
                }
                for (r, t) in x.iter().zip(&resp) {
                    for ((var, &m), &v) in variances[c].iter_mut().zip(&means[c]).zip(r) {
                        *var = finite(*var + (v - m).powi(2) * (t[c] / mass))?;
                    }
                }
                for v in &mut variances[c] {
                    *v = v.max(1e-6);
                }
            }
            let model = Self {
                weights,
                means,
                variances,
            };
            let mut likelihood = 0.;
            for (r, t) in x.iter().zip(&mut resp) {
                likelihood = finite(likelihood + model.posterior(r, t)?)?;
            }
            likelihood /= x.len() as f64;
            if (likelihood - last).abs() <= 1e-7 {
                return Ok(model);
            }
            last = likelihood;
        }
        Err(invalid("Gaussian mixture did not converge"))
    }
    fn posterior(&self, row: &Row, prob: &mut [f64]) -> Result<f64> {
        for (i, s) in prob.iter_mut().enumerate() {
            *s = self.weights[i].ln();
            for ((&v, &m), &var) in row.iter().zip(&self.means[i]).zip(&self.variances[i]) {
                *s -= 0.5 * (std::f64::consts::TAU.ln() + var.ln() + (v - m).powi(2) / var);
            }
            finite(*s)?;
        }
        let max = prob.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for s in &mut *prob {
            *s = (*s - max).exp();
        }
        let sum = prob.iter().sum::<f64>();
        for s in prob {
            *s /= sum;
        }
        finite(max + sum.ln())
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.means[0].len())?;
        x.iter()
            .map(|row| {
                let mut p = vec![0.; self.weights.len()];
                self.posterior(row, &mut p)?;
                Ok(p)
            })
            .collect()
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        let ids = (0..self.weights.len()).collect::<Vec<_>>();
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|p| crate::most_likely(&ids, p))
            .collect())
    }
    pub fn means(&self) -> &[Row] {
        &self.means
    }
    pub fn variances(&self) -> &[Row] {
        &self.variances
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}
checked_model!(GaussianMixture, |m| {
    let k = m.weights.len();
    let p = width(&m.means)?;
    require(
        vector(&m.weights, k)
            && m.weights.iter().all(|v| *v > 0.)
            && (m.weights.iter().sum::<f64>() - 1.).abs() < 1e-8
            && matrix(&m.means, k, p)
            && matrix(&m.variances, k, p)
            && m.variances.iter().flatten().all(|v| *v > 0.),
    )?;
    Ok(p)
});
