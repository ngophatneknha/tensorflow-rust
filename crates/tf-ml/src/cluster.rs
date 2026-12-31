use crate::{check, finite, invalid, neighbors::squared_distance, width, Result, Row};
use tf_core::Rng;

fn nearest(row: &[f64], centers: &[Row]) -> Result<(usize, f64)> {
    let mut best = (0, f64::INFINITY);
    for (j, c) in centers.iter().enumerate() {
        let d = squared_distance(row, c)?;
        if d < best.1 {
            best = (j, d);
        }
    }
    Ok(best)
}

/// One seeded k-means++ initialization followed by Lloyd iterations.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct KMeans {
    centers: Vec<Row>,
    inertia: f64,
    iterations: usize,
}
impl KMeans {
    pub fn fit(x: &[Row], k: usize, seed: u64) -> Result<Self> {
        let p = width(x)?;
        if k == 0 || k > x.len() {
            return Err(invalid("invalid cluster count"));
        }
        let mut rng = Rng::from_seed(seed);
        let mut centers = vec![x[rng.gen_range(x.len())].clone()];
        let mut weights = vec![f64::INFINITY; x.len()];
        while centers.len() < k {
            let last = &centers[centers.len() - 1];
            for (d, row) in weights.iter_mut().zip(x) {
                *d = d.min(squared_distance(row, last)?);
            }
            let total = finite(weights.iter().sum())?;
            if total == 0. {
                return Err(invalid("fewer distinct points than clusters"));
            }
            let mut draw = rng.next_f32() as f64 * total;
            let pick = weights
                .iter()
                .position(|&w| {
                    draw -= w;
                    draw < 0.
                })
                .ok_or_else(|| invalid("cannot sample cluster center"))?;
            centers.push(x[pick].clone());
        }
        let mut labels = vec![usize::MAX; x.len()];
        for iterations in 1..=300 {
            let mut changed = false;
            let mut means = vec![vec![0.; p]; k];
            let mut counts = vec![0; k];
            let mut inertia = 0.;
            for (row, label) in x.iter().zip(&mut labels) {
                let (j, d) = nearest(row, &centers)?;
                inertia = finite(inertia + d)?;
                changed |= j != *label;
                *label = j;
                counts[j] += 1;
                for (m, v) in means[j].iter_mut().zip(row) {
                    *m = finite(*m + (v - *m) / counts[j] as f64)?;
                }
            }
            if counts.contains(&0) {
                return Err(invalid("empty cluster, retry with a different seed"));
            }
            if !changed {
                return Ok(Self {
                    centers,
                    inertia,
                    iterations,
                });
            }
            centers = means;
        }
        Err(invalid("k-means did not converge in 300 iterations"))
    }
    pub fn centers(&self) -> &[Row] {
        &self.centers
    }
    pub fn inertia(&self) -> f64 {
        self.inertia
    }
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        check(x, self.centers[0].len())?;
        x.iter()
            .map(|row| Ok(nearest(row, &self.centers)?.0))
            .collect()
    }
}
use crate::persistence::{checked_model, require};
checked_model!(KMeans, |m| {
    require(m.inertia.is_finite() && m.inertia >= 0. && m.iterations > 0)?;
    width(&m.centers)
});
