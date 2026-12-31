//! Discrete multiclass AdaBoost (SAMME) using weighted-error decision stumps.
use crate::{
    check, classes, finite, invalid, most_likely, paired,
    persistence::{checked_model, labels_ok, require, vector},
    width, Result, Row,
};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Stump {
    feature: usize,
    threshold: f64,
    left: usize,
    right: usize,
}
impl Stump {
    fn code(&self, row: &[f64]) -> usize {
        if row[self.feature] <= self.threshold {
            self.left
        } else {
            self.right
        }
    }
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct AdaBoostClassifier {
    p: usize,
    labels: Vec<usize>,
    stumps: Vec<Stump>,
    weights: Row,
}
impl AdaBoostClassifier {
    pub fn fit(x: &[Row], y: &[usize], rounds: usize, learning_rate: f64) -> Result<Self> {
        paired(x, y)?;
        let p = width(x)?;
        let (labels, codes) = classes(y);
        let k = labels.len();
        if k < 2 || rounds == 0 || !(learning_rate > 0. && learning_rate <= 1.) {
            return Err(invalid(
                "SAMME needs multiple classes, positive rounds and learning rate in (0,1]",
            ));
        }
        // Feature order never changes as sample weights evolve.
        let order = (0..p)
            .map(|j| {
                let mut ids = (0..x.len()).collect::<Vec<_>>();
                ids.sort_unstable_by(|&a, &b| x[a][j].total_cmp(&x[b][j]));
                ids
            })
            .collect::<Vec<_>>();
        let mut w = vec![1. / x.len() as f64; x.len()];
        let mut stumps = vec![];
        let mut weights = vec![];
        let ids = (0..k).collect::<Vec<_>>();
        for _ in 0..rounds {
            let mut counts = vec![0.; k];
            for (&c, &v) in codes.iter().zip(&w) {
                counts[c] += v;
            }
            let mode = most_likely(&ids, &counts);
            let mut best = Stump {
                feature: 0,
                threshold: x[0][0],
                left: mode,
                right: mode,
            };
            let mut mass = counts[mode];
            for (feature, rows) in order.iter().enumerate() {
                let mut l = vec![0.; k];
                let mut r = counts.clone();
                for pair in rows.windows(2) {
                    let i = pair[0];
                    l[codes[i]] += w[i];
                    r[codes[i]] -= w[i];
                    let (a, b) = (x[i][feature], x[pair[1]][feature]);
                    if a == b {
                        continue;
                    }
                    let left = most_likely(&ids, &l);
                    let right = most_likely(&ids, &r);
                    let score = l[left] + r[right];
                    if score > mass {
                        mass = score;
                        let mid = a.midpoint(b);
                        best = Stump {
                            feature,
                            threshold: if mid < b { mid } else { a },
                            left,
                            right,
                        };
                    }
                }
            }
            let mistakes = |i: usize| best.code(&x[i]) != codes[i];
            let error = (0..x.len())
                .filter(|&i| mistakes(i))
                .map(|i| w[i])
                .sum::<f64>();
            if error >= 1. - 1. / k as f64 - 1e-14 {
                if stumps.is_empty() {
                    return Err(invalid("no stump beats random guessing"));
                }
                break;
            }
            if error == 0. {
                // A perfect learner has infinite SAMME weight and dominates every vote.
                stumps = vec![best];
                weights = vec![1.];
                break;
            }
            let alpha =
                finite(learning_rate * ((1. - error).ln() - error.ln() + ((k - 1) as f64).ln()))?;
            let decay = (-alpha).exp();
            for (i, v) in w.iter_mut().enumerate() {
                if !mistakes(i) {
                    *v *= decay;
                }
            }
            let sum = finite(w.iter().sum())?;
            for v in &mut w {
                *v = finite(*v / sum)?;
            }
            weights.push(alpha);
            stumps.push(best);
        }
        Ok(Self {
            p,
            labels,
            stumps,
            weights,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn estimator_weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        check(x, self.p)?;
        x.iter()
            .map(|r| {
                let mut votes = vec![0.; self.labels.len()];
                for (s, w) in self.stumps.iter().zip(&self.weights) {
                    let c = s.code(r);
                    votes[c] = finite(votes[c] + w)?;
                }
                Ok(most_likely(&self.labels, &votes))
            })
            .collect()
    }
}
checked_model!(AdaBoostClassifier, |m| {
    let k = m.labels.len();
    require(
        labels_ok(&m.labels, 2)
            && vector(&m.weights, m.stumps.len())
            && m.weights.iter().all(|w| *w > 0.)
            && m.stumps
                .iter()
                .all(|s| s.feature < m.p && s.threshold.is_finite() && s.left < k && s.right < k),
    )?;
    Ok(m.p)
});
