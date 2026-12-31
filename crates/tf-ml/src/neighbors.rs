use crate::{check, classes, finite, invalid, most_likely, paired, width, Result, Row};

pub(crate) fn squared_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    finite(a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum())
}

/// Euclidean, uniform-weight nearest neighbors. Distance ties use input order.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct KNeighborsClassifier {
    x: Vec<Row>,
    codes: Vec<usize>,
    labels: Vec<usize>,
    k: usize,
}

impl KNeighborsClassifier {
    pub fn fit(x: &[Row], y: &[usize], k: usize) -> Result<Self> {
        paired(x, y)?;
        width(x)?;
        if k == 0 || k > x.len() {
            return Err(invalid(
                "k must be between one and the training sample count",
            ));
        }
        let (labels, codes) = classes(y);
        Ok(Self {
            x: x.to_vec(),
            codes,
            labels,
            k,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.x[0].len())?;
        x.iter()
            .map(|row| {
                let mut distances = self
                    .x
                    .iter()
                    .enumerate()
                    .map(|(i, point)| Ok((squared_distance(row, point)?, i)))
                    .collect::<Result<Vec<_>>>()?;
                distances.select_nth_unstable_by(self.k - 1, |a, b| {
                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                });
                let mut votes = vec![0.; self.labels.len()];
                for &(_, index) in &distances[..self.k] {
                    votes[self.codes[index]] += 1.;
                }
                for v in &mut votes {
                    *v /= self.k as f64;
                }
                Ok(votes)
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
use crate::persistence::{checked_model, labels_ok, require};
checked_model!(KNeighborsClassifier, |m| {
    require(
        labels_ok(&m.labels, 1)
            && m.codes.len() == m.x.len()
            && m.codes.iter().all(|&i| i < m.labels.len())
            && m.k > 0
            && m.k <= m.x.len(),
    )?;
    width(&m.x)
});
