//! Soft-margin C-SVC. Each one-vs-one problem uses a deterministic SMO solver.
use crate::{
    check, classes, finite, invalid, neighbors::squared_distance, paired, width, Result, Row,
};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Kernel {
    Linear,
    Rbf { gamma: f64 },
}
impl Kernel {
    fn eval(self, a: &[f64], b: &[f64]) -> Result<f64> {
        match self {
            Self::Linear => finite(a.iter().zip(b).map(|(a, b)| a * b).sum()),
            Self::Rbf { gamma } => Ok((-gamma * squared_distance(a, b)?).exp()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SvmOptions {
    pub kernel: Kernel,
    pub c: f64,
    /// Maximum gap between feasible upper and lower KKT bounds.
    pub tolerance: f64,
    /// Maximum number of two-variable updates per pair of classes.
    pub max_iter: usize,
}
impl Default for SvmOptions {
    fn default() -> Self {
        Self {
            kernel: Kernel::Linear,
            c: 1.,
            tolerance: 1e-6,
            max_iter: 100_000,
        }
    }
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct Pair {
    support: Vec<Row>,
    signed: Row,
    bias: f64,
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct SvmClassifier {
    labels: Vec<usize>,
    kernel: Kernel,
    pairs: Vec<Pair>,
}

fn solve(x: &[&[f64]], sign: &[f64], opts: SvmOptions) -> Result<Pair> {
    let SvmOptions {
        kernel,
        c,
        tolerance,
        max_iter,
    } = opts;
    let n = x.len();
    let mut alpha = vec![0.; n];
    // Residuals are y - K (alpha * y), excluding the intercept.
    let mut residual = sign.to_vec();
    for iteration in 0..=max_iter {
        let (mut high, mut low) = (f64::NEG_INFINITY, f64::INFINITY);
        let (mut i, mut j) = (0, 0);
        for k in 0..n {
            let up = if sign[k] > 0. {
                alpha[k] < c
            } else {
                alpha[k] > 0.
            };
            let down = if sign[k] > 0. {
                alpha[k] > 0.
            } else {
                alpha[k] < c
            };
            if up && residual[k] > high {
                high = residual[k];
                i = k;
            }
            if down && residual[k] < low {
                low = residual[k];
                j = k;
            }
        }
        let gap = finite(high - low)?;
        if gap <= tolerance {
            let mut pair = Pair {
                support: Vec::new(),
                signed: Vec::new(),
                bias: high.midpoint(low),
            };
            for k in 0..n {
                if alpha[k] > 0. {
                    pair.support.push(x[k].to_vec());
                    pair.signed.push(alpha[k] * sign[k]);
                }
            }
            return Ok(pair);
        }
        // Check convergence after the last permitted update as well.
        if iteration == max_iter {
            break;
        }
        // Increase signed coefficient i and decrease j by the same amount.
        let limit_i = if sign[i] > 0. { c - alpha[i] } else { alpha[i] };
        let limit_j = if sign[j] > 0. { alpha[j] } else { c - alpha[j] };
        let curvature = match kernel {
            Kernel::Linear => squared_distance(x[i], x[j])?,
            Kernel::Rbf { gamma } => -2. * (-gamma * squared_distance(x[i], x[j])?).exp_m1(),
        };
        // Coincident points have a linear dual objective along this direction.
        let limit = limit_i.min(limit_j);
        let step = if curvature == 0. {
            limit
        } else {
            limit.min(gap / curvature)
        };
        if step == 0. {
            break;
        }
        alpha[i] = (alpha[i] + sign[i] * step).clamp(0., c);
        alpha[j] = (alpha[j] - sign[j] * step).clamp(0., c);
        for (r, row) in residual.iter_mut().zip(x) {
            let diff = kernel.eval(x[i], row)? - kernel.eval(x[j], row)?;
            *r = finite(*r - step * diff)?;
        }
    }
    Err(invalid(
        "SVM did not converge, standardize inputs or increase max_iter",
    ))
}
impl SvmClassifier {
    pub fn fit(x: &[Row], y: &[usize], options: SvmOptions) -> Result<Self> {
        paired(x, y)?;
        width(x)?;
        let (labels, codes) = classes(y);
        if labels.len() < 2
            || options.max_iter == 0
            || !(0.0..2.).contains(&options.tolerance)
            || options.tolerance == 0.
            || !options.c.is_finite()
            || options.c <= 0.
        {
            return Err(invalid("SVM needs two or more classes, positive C, 0 < tolerance < 2 and a positive iteration budget"));
        }
        if matches!(options.kernel,Kernel::Rbf{gamma} if gamma<=0. || !gamma.is_finite()) {
            return Err(invalid("RBF gamma must be finite and positive"));
        }
        let mut pairs = Vec::new();
        for a in 0..labels.len() {
            for b in a + 1..labels.len() {
                let mut rows = Vec::new();
                let mut sign = Vec::new();
                for (row, &k) in x.iter().zip(&codes) {
                    if k == a || k == b {
                        rows.push(row.as_slice());
                        sign.push(if k == b { 1. } else { -1. });
                    }
                }
                pairs.push(solve(&rows, &sign, options)?);
            }
        }
        Ok(Self {
            labels,
            kernel: options.kernel,
            pairs,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn support_counts(&self) -> Vec<usize> {
        self.pairs.iter().map(|p| p.signed.len()).collect()
    }
    /// Pair columns in ascending (i,j) order, i < j. Positive scores favor j.
    pub fn decision_function(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.pairs[0].support[0].len())?;
        x.iter()
            .map(|row| {
                self.pairs
                    .iter()
                    .map(|pair| {
                        let mut score = pair.bias;
                        for (v, w) in pair.support.iter().zip(&pair.signed) {
                            score += w * self.kernel.eval(v, row)?;
                        }
                        finite(score)
                    })
                    .collect()
            })
            .collect()
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        Ok(self
            .decision_function(x)?
            .into_iter()
            .map(|scores| {
                let mut votes = vec![0; self.labels.len()];
                let mut best = 0;
                let mut i = 0;
                for a in 0..votes.len() {
                    for b in a + 1..votes.len() {
                        votes[if scores[i] > 0. { b } else { a }] += 1;
                        i += 1;
                    }
                }
                for j in 1..votes.len() {
                    if votes[j] > votes[best] {
                        best = j;
                    }
                }
                self.labels[best]
            })
            .collect())
    }
}
use crate::persistence::{checked_model, labels_ok, matrix, require, vector};
checked_model!(SvmClassifier, |m| {
    let k = m.labels.len();
    require(labels_ok(&m.labels, 2) && k.checked_mul(k - 1).map(|n| n / 2) == Some(m.pairs.len()))?;
    let p = m.pairs[0].support.first().map_or(0, Vec::len);
    require(
        !matches!(m.kernel,Kernel::Rbf{gamma} if !gamma.is_finite() || gamma<=0.)
            && m.pairs.iter().all(|pair| {
                pair.bias.is_finite()
                    && matrix(&pair.support, pair.signed.len(), p)
                    && vector(&pair.signed, pair.support.len())
            }),
    )?;
    Ok(p)
});
