//! Gradient boosting with exact least-squares CART splits and shrinkage.
use crate::{
    check, classes, finite, invalid, logistic::softmax, most_likely, paired, width, Result, Row,
};

#[derive(Debug, Clone, Copy)]
pub struct BoostOptions {
    pub rounds: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
}
impl Default for BoostOptions {
    fn default() -> Self {
        Self {
            rounds: 100,
            learning_rate: 0.1,
            max_depth: 3,
            min_samples_leaf: 1,
        }
    }
}
impl BoostOptions {
    fn validate(self) -> Result<()> {
        if self.rounds == 0
            || self.min_samples_leaf == 0
            || self.max_depth > 32
            || !(self.learning_rate > 0. && self.learning_rate <= 1.)
        {
            return Err(invalid("positive rounds and min_samples_leaf, depth <= 32 and 0 < learning_rate <= 1 required"));
        }
        Ok(())
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
enum Tree {
    Leaf(f64),
    Branch {
        column: usize,
        threshold: f64,
        left: Box<Tree>,
        right: Box<Tree>,
    },
}
fn mean(y: &[f64]) -> Result<f64> {
    y.iter()
        .enumerate()
        .try_fold(0., |m, (i, &v)| finite(m + (v - m) / (i + 1) as f64))
}
// Pre-bin each column once per fit. Only the selected raw thresholds
// survive into the prediction trees, which use the ordinary snapshot format.
struct Bins {
    cuts: Row,
    codes: Vec<u8>,
}
fn bins(x: &[Row], count: Option<usize>) -> Result<Option<Vec<Bins>>> {
    let Some(count) = count else { return Ok(None) };
    if !(2..=256).contains(&count) {
        return Err(invalid("expected 2..=256 histogram bins"));
    }
    Ok(Some(
        (0..x[0].len())
            .map(|j| {
                let mut values = x.iter().map(|row| row[j]).collect::<Row>();
                values.sort_unstable_by(f64::total_cmp);
                values.dedup();
                let n = values.len().min(count);
                let cuts = (1..n)
                    .map(|i| {
                        let pos = i * values.len() / n;
                        let (a, b) = (values[pos - 1], values[pos]);
                        let mid = a.midpoint(b);
                        if mid < b {
                            mid
                        } else {
                            a
                        }
                    })
                    .collect::<Row>();
                let codes = x
                    .iter()
                    .map(|row| cuts.partition_point(|v| *v < row[j]) as u8)
                    .collect();
                Bins { cuts, codes }
            })
            .collect(),
    ))
}

impl Tree {
    fn fit(x: &[Row], y: &[f64], opts: BoostOptions, bins: Option<&[Bins]>) -> Result<Self> {
        Self::grow(x, y, (0..x.len()).collect(), opts, bins)
    }
    fn grow(
        x: &[Row],
        y: &[f64],
        mut indices: Vec<usize>,
        opts: BoostOptions,
        bins: Option<&[Bins]>,
    ) -> Result<Self> {
        let n = indices.len();
        let center = indices
            .iter()
            .enumerate()
            .try_fold(0., |m, (i, &j)| finite(m + (y[j] - m) / (i + 1) as f64))?;
        let leaf = Self::Leaf(finite(center * opts.learning_rate)?);
        if opts.max_depth == 0 || opts.min_samples_leaf > n / 2 {
            return Ok(leaf);
        }
        let mut best = None;
        let mut gain = 0.;
        if let Some(bins) = bins {
            for (j, column) in bins.iter().enumerate() {
                let mut hist = vec![(0usize, 0.); column.cuts.len() + 1];
                for &i in &indices {
                    let bin = &mut hist[column.codes[i] as usize];
                    bin.0 += 1;
                    bin.1 += y[i] - center;
                }
                let (mut k, mut left) = (0, 0_f64);
                for ((count, sum), &cut) in hist.into_iter().zip(&column.cuts) {
                    k += count;
                    left += sum;
                    if k < opts.min_samples_leaf || n - k < opts.min_samples_leaf {
                        continue;
                    }
                    let improvement = finite(left.powi(2) * (1. / k as f64 + 1. / (n - k) as f64))?;
                    if improvement > gain {
                        gain = improvement;
                        best = Some((j, cut));
                    }
                }
            }
        } else {
            for j in 0..x[0].len() {
                indices.sort_unstable_by(|&a, &b| x[a][j].total_cmp(&x[b][j]));
                // Center first so the split criterion is invariant to large offsets.
                let mut left = 0.;
                for k in 1..n {
                    let prev = indices[k - 1];
                    left += y[prev] - center;
                    if k < opts.min_samples_leaf || n - k < opts.min_samples_leaf {
                        continue;
                    }
                    let (a, b) = (x[prev][j], x[indices[k]][j]);
                    if a == b {
                        continue;
                    }
                    let improvement = finite(left.powi(2) * (1. / k as f64 + 1. / (n - k) as f64))?;
                    if improvement > gain {
                        gain = improvement;
                        let mid = a.midpoint(b);
                        best = Some((j, if mid < b { mid } else { a }));
                    }
                }
            }
        }
        let Some((column, threshold)) = best else {
            return Ok(leaf);
        };
        let (left, right) = indices
            .into_iter()
            .partition(|&i| x[i][column] <= threshold);
        let child = BoostOptions {
            max_depth: opts.max_depth - 1,
            ..opts
        };
        Ok(Self::Branch {
            column,
            threshold,
            left: Box::new(Self::grow(x, y, left, child, bins)?),
            right: Box::new(Self::grow(x, y, right, child, bins)?),
        })
    }
    fn eval(&self, row: &[f64]) -> f64 {
        match self {
            Self::Leaf(v) => *v,
            Self::Branch {
                column,
                threshold,
                left,
                right,
            } => if row[*column] <= *threshold {
                left
            } else {
                right
            }
            .eval(row),
        }
    }
}

/// Squared-error regression. Each stage learns the current residuals.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct GradientBoostingRegressor {
    p: usize,
    base: f64,
    trees: Vec<Tree>,
}
impl GradientBoostingRegressor {
    pub fn fit(x: &[Row], y: &[f64], opts: BoostOptions) -> Result<Self> {
        Self::train(x, y, opts, None)
    }
    /// Bin distinct feature levels by rank once, then scan residual histograms at each split.
    pub fn fit_histogram(
        x: &[Row],
        y: &[f64],
        opts: BoostOptions,
        max_bins: usize,
    ) -> Result<Self> {
        Self::train(x, y, opts, Some(max_bins))
    }
    fn train(x: &[Row], y: &[f64], opts: BoostOptions, max_bins: Option<usize>) -> Result<Self> {
        paired(x, y)?;
        opts.validate()?;
        let p = width(x)?;
        let columns = bins(x, max_bins)?;
        let base = mean(y)?;
        let mut trees = Vec::new();
        let mut pred = vec![base; x.len()];
        for _ in 0..opts.rounds {
            let residual = y.iter().zip(&pred).map(|(a, b)| a - b).collect::<Row>();
            let tree = Tree::fit(x, &residual, opts, columns.as_deref())?;
            for (row, v) in x.iter().zip(&mut pred) {
                *v = finite(*v + tree.eval(row))?;
            }
            trees.push(tree);
        }
        Ok(Self { p, base, trees })
    }
    pub fn predict(&self, x: &[Row]) -> Result<Row> {
        check(x, self.p)?;
        x.iter()
            .map(|row| {
                self.trees
                    .iter()
                    .try_fold(self.base, |v, t| finite(v + t.eval(row)))
            })
            .collect()
    }
}

/// Multinomial log-loss boosting. All class gradients use the same pre-stage scores.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct GradientBoostingClassifier {
    p: usize,
    labels: Vec<usize>,
    base: Row,
    stages: Vec<Vec<Tree>>,
}
impl GradientBoostingClassifier {
    pub fn fit(x: &[Row], y: &[usize], opts: BoostOptions) -> Result<Self> {
        Self::train(x, y, opts, None)
    }
    /// Bin distinct feature levels by rank once, then scan residual histograms at each split.
    pub fn fit_histogram(
        x: &[Row],
        y: &[usize],
        opts: BoostOptions,
        max_bins: usize,
    ) -> Result<Self> {
        Self::train(x, y, opts, Some(max_bins))
    }
    fn train(x: &[Row], y: &[usize], opts: BoostOptions, max_bins: Option<usize>) -> Result<Self> {
        paired(x, y)?;
        opts.validate()?;
        let p = width(x)?;
        let columns = bins(x, max_bins)?;
        let (labels, codes) = classes(y);
        let k = labels.len();
        if k < 2 {
            return Err(invalid("boosting requires at least two classes"));
        }
        let mut base = vec![0.; k];
        for &label in &codes {
            base[label] += 1.;
        }
        for v in &mut base {
            *v = (*v / x.len() as f64).ln();
        }
        let mut scores = vec![base.clone(); x.len()];
        let mut stages = Vec::new();
        for _ in 0..opts.rounds {
            let mut residual = scores.clone();
            for (row, &label) in residual.iter_mut().zip(&codes) {
                softmax(row, label)?;
                row[label] -= 1.;
            }
            let mut stage = Vec::new();
            for c in 0..k {
                let values = residual.iter().map(|r| -r[c]).collect::<Row>();
                let t = Tree::fit(x, &values, opts, columns.as_deref())?;
                for (row, s) in x.iter().zip(&mut scores) {
                    s[c] = finite(s[c] + t.eval(row))?;
                }
                stage.push(t);
            }
            stages.push(stage);
        }
        Ok(Self {
            p,
            labels,
            base,
            stages,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.p)?;
        x.iter()
            .map(|row| {
                let mut values = self.base.clone();
                for stage in &self.stages {
                    for (v, t) in values.iter_mut().zip(stage) {
                        *v = finite(*v + t.eval(row))?;
                    }
                }
                softmax(&mut values, 0)?;
                Ok(values)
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
use crate::persistence::{checked_model, labels_ok, require, vector};
impl Tree {
    fn valid(&self, p: usize, depth: usize) -> bool {
        match self {
            Self::Leaf(v) => v.is_finite(),
            Self::Branch {
                column,
                threshold,
                left,
                right,
            } => {
                depth < 32
                    && *column < p
                    && threshold.is_finite()
                    && left.valid(p, depth + 1)
                    && right.valid(p, depth + 1)
            }
        }
    }
}
checked_model!(GradientBoostingRegressor, |m| {
    require(
        m.p > 0
            && m.base.is_finite()
            && !m.trees.is_empty()
            && m.trees.iter().all(|t| t.valid(m.p, 0)),
    )?;
    Ok(m.p)
});
checked_model!(GradientBoostingClassifier, |m| {
    let k = m.labels.len();
    require(
        m.p > 0
            && labels_ok(&m.labels, 2)
            && vector(&m.base, k)
            && !m.stages.is_empty()
            && m.stages
                .iter()
                .all(|s| s.len() == k && s.iter().all(|t| t.valid(m.p, 0))),
    )?;
    Ok(m.p)
});
