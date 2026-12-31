//! Metrics for single-output classification and regression.
use crate::{finite, invalid, paired, Result, Row};
use std::collections::BTreeSet;

pub fn accuracy_score(y: &[usize], pred: &[usize]) -> Result<f64> {
    paired(y, pred)?;
    Ok(y.iter().zip(pred).filter(|(a, b)| a == b).count() as f64 / y.len() as f64)
}

#[derive(Debug, Clone)]
pub struct ClassificationReport {
    pub labels: Vec<usize>,
    /// Rows are true classes, columns are predicted classes, both sorted.
    pub confusion: Vec<Vec<usize>>,
    pub precision: Row,
    pub recall: Row,
    pub f1: Row,
    pub macro_f1: f64,
    pub accuracy: f64,
}

/// Undefined class precision and recall are reported as zero.
pub fn classification_report(y: &[usize], pred: &[usize]) -> Result<ClassificationReport> {
    let accuracy = accuracy_score(y, pred)?;
    let labels = y
        .iter()
        .chain(pred)
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let k = labels.len();
    if k > 4096 {
        return Err(invalid("too many classes for a dense confusion matrix"));
    }
    let mut confusion = vec![vec![0; k]; k];
    let index = |v| labels.binary_search(v).expect("label included in union");
    for (a, b) in y.iter().zip(pred) {
        confusion[index(a)][index(b)] += 1;
    }
    let (mut precision, mut recall, mut f1) = (Vec::new(), Vec::new(), Vec::new());
    for (i, row) in confusion.iter().enumerate() {
        let hit = row[i] as f64;
        let actual = row.iter().sum::<usize>();
        let predicted = confusion.iter().map(|r| r[i]).sum::<usize>();
        precision.push(hit / predicted.max(1) as f64);
        recall.push(hit / actual.max(1) as f64);
        f1.push(2. * hit / (actual + predicted) as f64);
    }
    let macro_f1 = f1.iter().sum::<f64>() / k as f64;
    Ok(ClassificationReport {
        labels,
        confusion,
        precision,
        recall,
        f1,
        macro_f1,
        accuracy,
    })
}
pub fn mean_absolute_error(y: &[f64], pred: &[f64]) -> Result<f64> {
    paired(y, pred)?;
    finite(y.iter().zip(pred).map(|(a, b)| (a - b).abs()).sum::<f64>() / y.len() as f64)
}
pub fn mean_squared_error(y: &[f64], pred: &[f64]) -> Result<f64> {
    paired(y, pred)?;
    finite(
        y.iter()
            .zip(pred)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / y.len() as f64,
    )
}
pub fn root_mean_squared_error(y: &[f64], pred: &[f64]) -> Result<f64> {
    Ok(mean_squared_error(y, pred)?.sqrt())
}
pub fn r2_score(y: &[f64], pred: &[f64]) -> Result<f64> {
    if y.len() < 2 {
        return Err(invalid("R2 needs at least two samples"));
    }
    let error = mean_squared_error(y, pred)?;
    let mean = finite(y.iter().sum::<f64>() / y.len() as f64)?;
    let variance = finite(y.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / y.len() as f64)?;
    if variance == 0. {
        return Ok(if error == 0. { 1. } else { 0. });
    }
    finite(1. - error / variance)
}

fn areas(y: &[usize], scores: &[f64]) -> Result<(f64, f64)> {
    paired(y, scores)?;
    let pos = y.iter().filter(|&&v| v == 1).count();
    if pos == 0
        || pos == y.len()
        || y.iter().any(|&v| v > 1)
        || scores.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "expected both binary labels 0 and 1, and finite scores",
        ));
    }
    let neg = y.len() - pos;
    let mut order = (0..y.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]));
    let (mut tp, mut fp) = (0, 0);
    let (mut roc, mut pr, mut precision) = (0., 0., 1_f64);
    for group in order.chunk_by(|&a, &b| scores[a] == scores[b]) {
        let hits = group.iter().map(|&i| y[i]).sum::<usize>();
        let misses = group.len() - hits;
        roc += (tp as f64 + 0.5 * hits as f64) * misses as f64;
        tp += hits;
        fp += misses;
        let next = tp as f64 / (tp + fp) as f64;
        pr += precision.midpoint(next) * hits as f64;
        precision = next;
    }
    Ok((roc / pos as f64 / neg as f64, pr / pos as f64))
}
/// Binary ROC area. Larger scores favor class 1. Ties receive half credit.
pub fn roc_auc_score(y: &[usize], scores: &[f64]) -> Result<f64> {
    Ok(areas(y, scores)?.0)
}
/// Trapezoidal PR area starting at recall 0 and precision 1. Distinct from average precision.
pub fn pr_auc_score(y: &[usize], scores: &[f64]) -> Result<f64> {
    Ok(areas(y, scores)?.1)
}

/// Mean negative natural log likelihood with a probability floor of f64::EPSILON.
pub fn log_loss(y: &[usize], probabilities: &[Row], classes: &[usize]) -> Result<f64> {
    paired(y, probabilities)?;
    if !crate::persistence::labels_ok(classes, 2) {
        return Err(invalid("expected sorted distinct class labels"));
    }
    crate::check(probabilities, classes.len())?;
    let mut total = 0.;
    for (row, label) in probabilities.iter().zip(y) {
        if row.iter().any(|&p| !(0.0..=1.).contains(&p))
            || (row.iter().sum::<f64>() - 1.).abs() > 1e-8
        {
            return Err(invalid("invalid probability distribution"));
        }
        let k = classes
            .binary_search(label)
            .map_err(|_| invalid("unknown class label"))?;
        total -= row[k].max(f64::EPSILON).ln();
    }
    Ok(total / y.len() as f64)
}

/// Mean Euclidean silhouette. A singleton contributes zero.
pub fn silhouette_score(x: &[Row], labels: &[usize]) -> Result<f64> {
    paired(x, labels)?;
    crate::width(x)?;
    let (classes, code) = crate::classes(labels);
    let k = classes.len();
    if k < 2 || k >= x.len() {
        return Err(invalid("silhouette requires 2..n clusters"));
    }
    let mut n = vec![0; k];
    for &c in &code {
        n[c] += 1;
    }
    let mut sum = 0.;
    for (row, &own) in x.iter().zip(&code) {
        if n[own] == 1 {
            continue;
        }
        let mut dist = vec![0.; k];
        for (other, &c) in x.iter().zip(&code) {
            dist[c] = finite(dist[c] + crate::neighbors::squared_distance(row, other)?.sqrt())?;
        }
        let a = dist[own] / (n[own] - 1) as f64;
        let b = (0..k)
            .filter(|&i| i != own)
            .map(|i| dist[i] / n[i] as f64)
            .fold(f64::INFINITY, f64::min);
        if a.max(b) > 0. {
            sum += (b - a) / a.max(b);
        }
    }
    Ok(sum / x.len() as f64)
}
