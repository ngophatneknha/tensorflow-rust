//! CART classifiers with Gini splits and bootstrap aggregation.
use crate::{check, classes, invalid, most_likely, paired, width, Result, Row};
use rayon::prelude::*;
use tf_core::Rng;

#[derive(Clone, Copy, Debug)]
pub struct TreeOptions {
    /// Depth zero always emits a single leaf. Maximum supported depth is 64.
    pub max_depth: usize,
    pub min_samples_leaf: usize,
}
impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            max_depth: 32,
            min_samples_leaf: 1,
        }
    }
}
impl TreeOptions {
    fn validate(self) -> Result<()> {
        if self.max_depth > 64 || self.min_samples_leaf == 0 {
            return Err(invalid("max_depth must be <= 64 and min_samples_leaf >= 1"));
        }
        Ok(())
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Node {
    Leaf(Row),
    Split {
        column: usize,
        threshold: f64,
        left: Box<Node>,
        right: Box<Node>,
    },
}
impl Node {
    fn probabilities(&self, x: &[f64]) -> &[f64] {
        match self {
            Self::Leaf(p) => p,
            Self::Split {
                column,
                threshold,
                left,
                right,
            } => if x[*column] <= *threshold {
                left
            } else {
                right
            }
            .probabilities(x),
        }
    }
}

struct Training<'a> {
    x: &'a [Row],
    y: &'a [usize],
    n_classes: usize,
    options: TreeOptions,
    n_features: usize,
    random_threshold: bool,
}

impl Training<'_> {
    fn grow(&self, mut rows: Vec<usize>, depth: usize, rng: &mut Rng) -> Node {
        let mut counts = vec![0usize; self.n_classes];
        for &i in &rows {
            counts[self.y[i]] += 1;
        }
        let n = rows.len();
        let leaf = || Node::Leaf(counts.iter().map(|&c| c as f64 / n as f64).collect());
        let min = self.options.min_samples_leaf;
        if depth == self.options.max_depth || min > n / 2 || counts.contains(&n) {
            return leaf();
        }
        let mut features = (0..self.x[0].len()).collect::<Vec<_>>();
        if self.n_features < features.len() {
            rng.shuffle(&mut features);
        }
        let square_sum = counts.iter().map(|&c| (c as f64).powi(2)).sum::<f64>();
        let mut best = None;
        let mut best_score = f64::NEG_INFINITY;
        for (rank, &j) in features.iter().enumerate() {
            // Skip constant features until at least one valid split is found.
            if rank >= self.n_features && best.is_some() {
                break;
            }
            if self.random_threshold {
                let (lo, hi) = rows
                    .iter()
                    .map(|&i| self.x[i][j])
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                        (a.min(v), b.max(v))
                    });
                if lo == hi {
                    continue;
                }
                let r = rng.next_f32() as f64;
                let cut = (1. - r) * lo + r * hi;
                let cut = if cut >= hi || cut < lo { lo } else { cut };
                let mut size = 0;
                let mut left = vec![0usize; self.n_classes];
                for &i in &rows {
                    if self.x[i][j] <= cut {
                        size += 1;
                        left[self.y[i]] += 1;
                    }
                }
                if size < min || n - size < min {
                    continue;
                }
                let score = counts
                    .iter()
                    .zip(&left)
                    .map(|(&c, &l)| {
                        (l as f64).powi(2) / size as f64
                            + ((c - l) as f64).powi(2) / (n - size) as f64
                    })
                    .sum();
                if score > best_score {
                    best_score = score;
                    best = Some((j, cut));
                }
                continue;
            }
            rows.sort_unstable_by(|&a, &b| self.x[a][j].total_cmp(&self.x[b][j]));
            let mut left = vec![0usize; self.n_classes];
            let mut right = counts.clone();
            let (mut l2, mut r2) = (0., square_sum);
            for i in 1..n {
                let class = self.y[rows[i - 1]];
                l2 += 2. * left[class] as f64 + 1.;
                r2 -= 2. * right[class] as f64 - 1.;
                left[class] += 1;
                right[class] -= 1;
                if i < min || n - i < min {
                    continue;
                }
                let (a, b) = (self.x[rows[i - 1]][j], self.x[rows[i]][j]);
                if a == b {
                    continue;
                }
                // Minimizing weighted Gini equals maximizing this score.
                let score = l2 / i as f64 + r2 / (n - i) as f64;
                if score > best_score {
                    best_score = score;
                    let mid = a.midpoint(b);
                    best = Some((j, if mid < b { mid } else { a }));
                }
            }
        }
        let Some((column, threshold)) = best else {
            return leaf();
        };
        let (left, right) = rows
            .into_iter()
            .partition(|&i| self.x[i][column] <= threshold);
        Node::Split {
            column,
            threshold,
            left: Box::new(self.grow(left, depth + 1, rng)),
            right: Box::new(self.grow(right, depth + 1, rng)),
        }
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct DecisionTreeClassifier {
    labels: Vec<usize>,
    n_features: usize,
    root: Node,
}
impl DecisionTreeClassifier {
    pub fn fit(x: &[Row], y: &[usize], options: TreeOptions) -> Result<Self> {
        paired(x, y)?;
        options.validate()?;
        let n_features = width(x)?;
        let (labels, codes) = classes(y);
        let train = Training {
            x,
            y: &codes,
            n_classes: labels.len(),
            options,
            n_features,
            random_threshold: false,
        };
        let root = train.grow((0..x.len()).collect(), 0, &mut Rng::from_seed(0));
        Ok(Self {
            labels,
            n_features,
            root,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.n_features)?;
        Ok(x.iter()
            .map(|row| self.root.probabilities(row).to_vec())
            .collect())
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        check(x, self.n_features)?;
        Ok(x.iter()
            .map(|row| most_likely(&self.labels, self.root.probabilities(row)))
            .collect())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ForestOptions {
    pub trees: usize,
    pub seed: u64,
    pub tree: TreeOptions,
    /// Features sampled at each split. None uses floor(sqrt(column_count)).
    pub max_features: Option<usize>,
}
impl Default for ForestOptions {
    fn default() -> Self {
        Self {
            trees: 100,
            seed: 42,
            tree: TreeOptions::default(),
            max_features: None,
        }
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct RandomForestClassifier {
    labels: Vec<usize>,
    n_features: usize,
    roots: Vec<Node>,
}
impl RandomForestClassifier {
    /// Bootstrap n rows per tree. Seeds and result order are independent of scheduling.
    pub fn fit(x: &[Row], y: &[usize], options: ForestOptions) -> Result<Self> {
        Self::train(x, y, options, false)
    }
    fn train(x: &[Row], y: &[usize], options: ForestOptions, extra: bool) -> Result<Self> {
        paired(x, y)?;
        options.tree.validate()?;
        let n_features = width(x)?;
        let m = options.max_features.unwrap_or_else(|| n_features.isqrt());
        if options.trees == 0 || m == 0 || m > n_features {
            return Err(invalid(
                "trees must be positive and max_features between 1 and the column count",
            ));
        }
        let (labels, codes) = classes(y);
        let train = Training {
            x,
            y: &codes,
            n_classes: labels.len(),
            options: options.tree,
            n_features: m,
            random_threshold: extra,
        };
        let mut rng = Rng::from_seed(options.seed);
        let seeds = (0..options.trees)
            .map(|_| rng.next_u64())
            .collect::<Vec<_>>();
        let roots = seeds
            .into_par_iter()
            .map(|seed| {
                let mut rng = Rng::from_seed(seed);
                let rows = if extra {
                    (0..x.len()).collect()
                } else {
                    (0..x.len()).map(|_| rng.gen_range(x.len())).collect()
                };
                train.grow(rows, 0, &mut rng)
            })
            .collect();
        Ok(Self {
            labels,
            n_features,
            roots,
        })
    }
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    /// Average leaf distributions with one vote per tree, in classes() order.
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.n_features)?;
        Ok(x.iter()
            .map(|row| {
                let mut votes = vec![0.; self.labels.len()];
                for tree in &self.roots {
                    for (p, q) in votes.iter_mut().zip(tree.probabilities(row)) {
                        *p += q;
                    }
                }
                for p in &mut votes {
                    *p /= self.roots.len() as f64;
                }
                votes
            })
            .collect())
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        Ok(self
            .predict_proba(x)?
            .iter()
            .map(|votes| most_likely(&self.labels, votes))
            .collect())
    }
}
use crate::persistence::{checked_model, labels_ok, require, vector};
impl Node {
    fn valid(&self, p: usize, k: usize, depth: usize) -> bool {
        match self {
            Self::Leaf(probs) => {
                vector(probs, k)
                    && probs.iter().all(|&v| v >= 0.)
                    && (probs.iter().sum::<f64>() - 1.).abs() < 1e-8
            }
            Self::Split {
                column,
                threshold,
                left,
                right,
            } => {
                depth < 64
                    && *column < p
                    && threshold.is_finite()
                    && left.valid(p, k, depth + 1)
                    && right.valid(p, k, depth + 1)
            }
        }
    }
}
checked_model!(DecisionTreeClassifier, |m| {
    require(
        m.n_features > 0
            && labels_ok(&m.labels, 1)
            && m.root.valid(m.n_features, m.labels.len(), 0),
    )?;
    Ok(m.n_features)
});
checked_model!(RandomForestClassifier, |m| {
    require(
        m.n_features > 0
            && labels_ok(&m.labels, 1)
            && !m.roots.is_empty()
            && m.roots
                .iter()
                .all(|t| t.valid(m.n_features, m.labels.len(), 0)),
    )?;
    Ok(m.n_features)
});

/// Extremely randomized trees. All rows are used and each sampled feature
/// proposes one uniform threshold in its observed range at each node.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct ExtraTreesClassifier {
    forest: RandomForestClassifier,
}
impl ExtraTreesClassifier {
    pub fn fit(x: &[Row], y: &[usize], options: ForestOptions) -> Result<Self> {
        Ok(Self {
            forest: RandomForestClassifier::train(x, y, options, true)?,
        })
    }
    pub fn classes(&self) -> &[usize] {
        self.forest.classes()
    }
    pub fn predict_proba(&self, x: &[Row]) -> Result<Vec<Row>> {
        self.forest.predict_proba(x)
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<usize>> {
        self.forest.predict(x)
    }
}
checked_model!(ExtraTreesClassifier, |m| {
    crate::ModelFile::input_width(&m.forest)
});
