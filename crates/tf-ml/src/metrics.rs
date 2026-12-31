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
