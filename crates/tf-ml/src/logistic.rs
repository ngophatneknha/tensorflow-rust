//! L2-regularized binary and multinomial logistic regression.
use crate::{check, classes, finite, invalid, most_likely, paired, width, Result, Row};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub struct LogisticOptions {
    /// Penalty on the summed negative log likelihood, excluding intercepts.
    pub l2: f64,
    pub tolerance: f64,
    pub max_iter: usize,
}
impl Default for LogisticOptions {
    fn default() -> Self {
        Self {
            l2: 1.,
            tolerance: 1e-8,
            max_iter: 500,
        }
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct LogisticRegression {
    labels: Vec<usize>,
    weights: Vec<Row>,
    iterations: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

// Normalize logits in place. Compute NLL before exponentiation to avoid log(0).
pub(crate) fn softmax(values: &mut [f64], target: usize) -> Result<f64> {
    let m = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gap = m - values[target];
    let mut sum = 0.;
    for v in values.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in values {
        *v /= sum;
    }
    finite(gap + sum.ln())
}

fn logits<'a>(
    row: &[f64],
    weights: impl Iterator<Item = &'a [f64]>,
    out: &mut [f64],
) -> Result<()> {
    // A binary model has a fixed zero logit for the first class.
    let start = usize::from(out.len() == 2);
    out[0] = 0.;
    for (score, w) in out[start..].iter_mut().zip(weights) {
        *score = finite(dot(row, w) + w[row.len()])?;
    }
    Ok(())
}

fn objective(x: &[Row], y: &[usize], k: usize, w: &[f64], l2: f64) -> Result<(f64, Row)> {
    let p = x[0].len();
    let mut grad = vec![0.; w.len()];
    let mut loss = 0.;
    let mut prob = vec![0.; k];
    for (row, &label) in x.iter().zip(y) {
        logits(row, w.chunks_exact(p + 1), &mut prob)?;
        loss += softmax(&mut prob, label)?;
        prob[label] -= 1.;
        for (g, &error) in grad
            .chunks_exact_mut(p + 1)
            .zip(&prob[usize::from(k == 2)..])
        {
            for (a, b) in g.iter_mut().zip(row) {
                *a += error * b;
            }
            g[p] += error;
        }
    }
    for (i, (&v, g)) in w.iter().zip(&mut grad).enumerate() {
        if i % (p + 1) != p {
            loss += 0.5 * l2 * v * v;
            *g += l2 * v;
        }
        finite(*g)?;
    }
    Ok((finite(loss)?, grad))
}

struct Step {
    s: Row,
    y: Row,
    rho: f64,
}
fn axpy(a: &mut [f64], scale: f64, b: &[f64]) {
    for (v, &d) in a.iter_mut().zip(b) {
        *v += scale * d;
    }
}

/// Two-loop L-BFGS recursion. No dense Hessian is allocated.
fn direction(grad: &[f64], history: &VecDeque<Step>) -> Row {
    let mut q = grad.to_vec();
    let mut alpha = Vec::new();
    for h in history.iter().rev() {
        let a = h.rho * dot(&h.s, &q);
        axpy(&mut q, -a, &h.y);
        alpha.push(a);
    }
    if let Some(last) = history.back() {
        let scale = dot(&last.s, &last.y) / dot(&last.y, &last.y);
        for v in &mut q {
            *v *= scale;
        }
    }
    for (h, a) in history.iter().zip(alpha.into_iter().rev()) {
        let b = h.rho * dot(&h.y, &q);
        axpy(&mut q, a - b, &h.s);
    }
    q
}

impl LogisticRegression {
    pub fn fit(x: &[Row], y: &[usize], options: LogisticOptions) -> Result<Self> {
        paired(x, y)?;
        let p = width(x)?;
        let (labels, codes) = classes(y);
        let k = labels.len();
        let LogisticOptions {
            l2,
            tolerance,
            max_iter,
        } = options;
        if k < 2
            || !l2.is_finite()
            || l2 <= 0.
            || !tolerance.is_finite()
            || tolerance <= 0.
            || max_iter == 0
        {
            return Err(invalid("logistic regression requires at least two classes and positive finite l2, tolerance and max_iter"));
        }
        let mut w = vec![0.; (p + 1) * if k == 2 { 1 } else { k }];
        let (mut loss, mut grad) = objective(x, &codes, k, &w, l2)?;
        let mut history = VecDeque::new();
        for iterations in 0..=max_iter {
            if grad.iter().all(|g| g.abs() <= tolerance) {
                return Ok(Self {
                    labels,
                    weights: w.chunks_exact(p + 1).map(|v| v.to_vec()).collect(),
                    iterations,
                });
            }
            if iterations == max_iter {
                break;
            }
            let step = direction(&grad, &history);
            let descent = finite(dot(&step, &grad))?;
            let mut rate = 1.;
            let mut next = None;
            for _ in 0..64 {
                let mut candidate = w.clone();
                axpy(&mut candidate, -rate, &step);
                if let Ok((value, g)) = objective(x, &codes, k, &candidate, l2) {
                    let rounding = 8. * f64::EPSILON * loss.max(1.);
                    if value <= loss - 1e-4 * rate * descent + rounding {
                        next = Some((candidate, value, g));
                        break;
                    }
                }
                rate *= 0.5;
            }
            let Some((candidate, value, g)) = next else {
                break;
            };
            let mut s = candidate.clone();
            let mut delta = g.clone();
            axpy(&mut s, -1., &w);
            axpy(&mut delta, -1., &grad);
            let sy = dot(&s, &delta);
            if sy > 1e-24 {
                if history.len() == 10 {
                    history.pop_front();
                }
                history.push_back(Step {
                    s,
                    y: delta,
                    rho: 1. / sy,
                });
            }
            w = candidate;
            loss = value;
            grad = g;
        }
        Err(invalid(
            "logistic regression did not converge, standardize features or increase max_iter",
        ))
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    /// Last column is the intercept. For two classes the row represents the higher label.
    pub fn weights(&self) -> &[Row] {
        &self.weights
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.weights[0].len() - 1)?;
        x.iter()
            .map(|row| {
                let mut prob = vec![0.; self.labels.len()];
                logits(row, self.weights.iter().map(Vec::as_slice), &mut prob)?;
                softmax(&mut prob, 0)?;
                Ok(prob)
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

use crate::persistence::{checked_model, labels_ok, matrix, require};
checked_model!(LogisticRegression, |m| {
    let k = m.labels.len();
    let n = m.weights.first().map_or(0, Vec::len);
    require(
        labels_ok(&m.labels, 2) && n >= 2 && matrix(&m.weights, if k == 2 { 1 } else { k }, n),
    )?;
    Ok(n - 1)
});

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gradient_agrees_with_central_differences() -> Result<()> {
        let x = vec![vec![0.4, -1.2], vec![1.1, 0.3], vec![0.9, 0.1]];
        for (k, y) in [(2, [0, 1, 1]), (3, [0, 1, 2])] {
            let mut w = vec![0.11, -0.36, 0.5];
            if k == 3 {
                w.extend([0.2, -0.17, 0.31, 0.03, -0.23, 0.1]);
            }
            let (_, g) = objective(&x, &y, k, &w, 0.7)?;
            for (i, &expected) in g.iter().enumerate() {
                let at = |delta| {
                    let mut v = w.clone();
                    v[i] += delta;
                    objective(&x, &y, k, &v, 0.7).unwrap().0
                };
                let h = 1e-5;
                assert!(((at(h) - at(-h)) / (2. * h) - expected).abs() < 1e-8);
            }
        }
        Ok(())
    }
}
