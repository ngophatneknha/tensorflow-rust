//! Reproducible sampling using a local RNG independent of neural network training.
use crate::{finite, invalid, Dataset, Result};
use std::collections::BTreeMap;
use tf_core::Rng;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fold {
    pub train: Vec<usize>,
    pub test: Vec<usize>,
}

fn count(n: usize, fraction: f64) -> Result<usize> {
    let test = (n as f64 * fraction).ceil() as usize;
    if !fraction.is_finite() || test == 0 || test >= n {
        return Err(invalid(
            "test fraction must leave nonempty training and test sets",
        ));
    }
    Ok(test)
}

impl<Y: Clone> Dataset<Y> {
    /// Return (training, test), rounding the requested test size up.
    pub fn train_test_split(&self, fraction: f64, seed: u64) -> Result<(Self, Self)> {
        let k = count(self.len(), fraction)?;
        let mut rows = (0..self.len()).collect::<Vec<_>>();
        Rng::from_seed(seed).shuffle(&mut rows);
        Ok((self.select(&rows[k..])?, self.select(&rows[..k])?))
    }
}

impl<Y: Ord + Clone> Dataset<Y> {
    /// Each class must appear in both partitions. Allocation rounds to the
    /// exact requested total while keeping at least one example on each side.
    pub fn stratified_split(&self, fraction: f64, seed: u64) -> Result<(Self, Self)> {
        let n = count(self.len(), fraction)?;
        let mut groups = BTreeMap::new();
        for (i, y) in self.targets().iter().enumerate() {
            groups.entry(y).or_insert_with(Vec::new).push(i);
        }
        let mut groups = groups.into_values().collect::<Vec<_>>();
        if n < groups.len() || self.len() - n < groups.len() || groups.iter().any(|g| g.len() < 2) {
            return Err(invalid("stratification requires each class in both splits"));
        }
        let ideal = groups
            .iter()
            .map(|g| g.len() as f64 * n as f64 / self.len() as f64)
            .collect::<Vec<_>>();
        let mut counts = groups
            .iter()
            .zip(&ideal)
            .map(|(g, &target)| (target as usize).clamp(1, g.len() - 1))
            .collect::<Vec<_>>();
        let mut total = counts.iter().sum::<usize>();
        while total != n {
            let increase = total < n;
            let index = (0..groups.len())
                .filter(|&i| {
                    if increase {
                        counts[i] + 1 < groups[i].len()
                    } else {
                        counts[i] > 1
                    }
                })
                .max_by(|&i, &j| {
                    let diff = |k: usize| ideal[k] - counts[k] as f64;
                    if increase {
                        diff(i).total_cmp(&diff(j))
                    } else {
                        diff(j).total_cmp(&diff(i))
                    }
                })
                .ok_or_else(|| invalid("cannot allocate stratified split"))?;
            if increase {
                counts[index] += 1;
                total += 1;
            } else {
                counts[index] -= 1;
                total -= 1;
            }
        }
        let mut rng = Rng::from_seed(seed);
        let (mut train, mut test) = (Vec::new(), Vec::new());
        for (g, k) in groups.iter_mut().zip(counts) {
            rng.shuffle(g);
            test.extend_from_slice(&g[..k]);
            train.extend_from_slice(&g[k..]);
        }
        rng.shuffle(&mut train);
        rng.shuffle(&mut test);
        Ok((self.select(&train)?, self.select(&test)?))
    }
}

fn check_fold_size(n: usize, k: usize) -> Result<()> {
    if k < 2 || k > n {
        return Err(invalid("fold count must be between 2 and the sample count"));
    }
    // Both partition constructors materialize n indices per fold.
    if n.saturating_mul(k) > 64 * 1024 * 1024 {
        return Err(invalid("too many fold indices, reduce the number of folds"));
    }
    Ok(())
}

/// Each row is held out once. Pass None to keep the original order.
pub fn k_fold(n: usize, k: usize, seed: Option<u64>) -> Result<Vec<Fold>> {
    check_fold_size(n, k)?;
    let mut rows = (0..n).collect::<Vec<_>>();
    if let Some(seed) = seed {
        Rng::from_seed(seed).shuffle(&mut rows);
    }
    let mut start = 0;
    Ok((0..k)
        .map(|i| {
            let end = start + n / k + usize::from(i < n % k);
            let test = rows[start..end].to_vec();
            let train = [&rows[..start], &rows[end..]].concat();
            start = end;
            Fold { train, test }
        })
        .collect())
}

/// Fit a fresh model (including preprocessing) inside the callback per fold.
pub fn cross_validate<Y: Clone>(
    data: &Dataset<Y>,
    k: usize,
    seed: Option<u64>,
    mut evaluate: impl FnMut(&Dataset<Y>, &Dataset<Y>) -> Result<f64>,
) -> Result<Vec<f64>> {
    k_fold(data.len(), k, seed)?
        .into_iter()
        .map(|f| finite(evaluate(&data.select(&f.train)?, &data.select(&f.test)?)?))
        .collect()
}

/// Each class occurs in every test fold. Fold sizes and per-class counts differ by at most one.
pub fn stratified_k_fold<Y: Ord>(y: &[Y], k: usize, seed: Option<u64>) -> Result<Vec<Fold>> {
    check_fold_size(y.len(), k)?;
    let mut groups = BTreeMap::new();
    for (i, c) in y.iter().enumerate() {
        groups.entry(c).or_insert_with(Vec::new).push(i);
    }
    let mut rng = seed.map(Rng::from_seed);
    let mut assignment = vec![0; y.len()];
    let mut cursor = 0;
    for mut rows in groups.into_values() {
        if rows.len() < k {
            return Err(invalid(
                "each class needs at least as many samples as folds",
            ));
        }
        if let Some(rng) = &mut rng {
            rng.shuffle(&mut rows);
        }
        for i in rows {
            assignment[i] = cursor;
            cursor = (cursor + 1) % k;
        }
    }
    Ok((0..k)
        .map(|j| {
            let (test, train) = (0..y.len()).partition(|&i| assignment[i] == j);
            Fold { train, test }
        })
        .collect())
}

fn validate_folds(folds: &[Fold], n: usize) -> Result<()> {
    if folds.len() < 2 {
        return Err(invalid("expected at least two folds"));
    }
    let mut held = vec![false; n];
    for f in folds {
        let mut seen = vec![false; n];
        if f.train.is_empty() || f.test.is_empty() || f.train.len() + f.test.len() != n {
            return Err(invalid("each fold must partition all samples"));
        }
        for &i in f.train.iter().chain(&f.test) {
            if i >= n || std::mem::replace(&mut seen[i], true) {
                return Err(invalid("invalid or overlapping fold indices"));
            }
        }
        for &i in &f.test {
            if std::mem::replace(&mut held[i], true) {
                return Err(invalid("duplicate validation row across folds"));
            }
        }
    }
    if held.contains(&false) {
        return Err(invalid("each row must be validated once"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum Objective {
    Minimize,
    Maximize,
}

#[derive(Debug, PartialEq)]
pub struct Trial<P> {
    pub params: P,
    pub scores: Vec<f64>,
    pub mean: f64,
    /// Population standard deviation across the validation folds.
    pub std_dev: f64,
}

#[derive(Debug)]
pub struct SearchResult<P, M> {
    pub trials: Vec<Trial<P>>,
    pub best_index: usize,
    /// Winner fitted once on all rows supplied to the search.
    pub model: M,
}
impl<P, M> SearchResult<P, M> {
    pub fn best(&self) -> &Trial<P> {
        &self.trials[self.best_index]
    }
}

/// Enumerate an explicit list of configurations. A configuration may be a tuple or struct.
pub struct GridSearchCV<P> {
    candidates: Vec<P>,
    objective: Objective,
}
impl<P: Clone> GridSearchCV<P> {
    pub fn new(candidates: Vec<P>, objective: Objective) -> Self {
        Self {
            candidates,
            objective,
        }
    }

    pub fn fit<Y: Clone, M: crate::Predict<Output = Y>>(
        &self,
        data: &Dataset<Y>,
        folds: &[Fold],
        train: impl FnMut(&Dataset<Y>, &P) -> Result<M>,
        mut score: impl FnMut(&[Y], &[Y]) -> Result<f64>,
    ) -> Result<SearchResult<P, M>> {
        self.fit_with(data, folds, train, |m, d| {
            score(d.targets(), &m.predict(d.features())?)
        })
    }
    /// Custom evaluator for probabilities, decision scores or application-specific models.
    pub fn fit_with<Y: Clone, M>(
        &self,
        data: &Dataset<Y>,
        folds: &[Fold],
        mut train: impl FnMut(&Dataset<Y>, &P) -> Result<M>,
        mut evaluate: impl FnMut(&M, &Dataset<Y>) -> Result<f64>,
    ) -> Result<SearchResult<P, M>> {
        if self.candidates.is_empty() {
            return Err(invalid("empty search grid"));
        }
        validate_folds(folds, data.len())?;
        let mut trials = Vec::new();
        let mut best_index = 0;
        let mut best = f64::NEG_INFINITY;
        for (i, params) in self.candidates.iter().enumerate() {
            let mut scores = Vec::new();
            for (j, fold) in folds.iter().enumerate() {
                let mut run = || {
                    let model = train(&data.select(&fold.train)?, params)?;
                    finite(evaluate(&model, &data.select(&fold.test)?)?)
                };
                scores.push(
                    run().map_err(|e| {
                        invalid(format!("candidate {}, fold {}: {e}", i + 1, j + 1))
                    })?,
                );
            }
            let n = scores.len() as f64;
            let mean = finite(scores.iter().sum::<f64>() / n)?;
            let std_dev =
                finite((scores.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt())?;
            let utility = match self.objective {
                Objective::Maximize => mean,
                Objective::Minimize => -mean,
            };
            if utility > best {
                best = utility;
                best_index = i;
            }
            trials.push(Trial {
                params: params.clone(),
                scores,
                mean,
                std_dev,
            });
        }
        let model = train(data, &trials[best_index].params)?;
        Ok(SearchResult {
            trials,
            best_index,
            model,
        })
    }
}

/// Uniformly sample candidate indices without replacement, using a local RNG.
pub struct RandomizedSearchCV<P> {
    candidates: Vec<P>,
    n_iter: usize,
    seed: u64,
    objective: Objective,
}
impl<P: Clone> RandomizedSearchCV<P> {
    pub fn new(candidates: Vec<P>, n_iter: usize, seed: u64, objective: Objective) -> Self {
        Self {
            candidates,
            n_iter,
            seed,
            objective,
        }
    }
    pub fn sample(&self) -> Result<GridSearchCV<P>> {
        if self.n_iter == 0 || self.n_iter > self.candidates.len() {
            return Err(invalid("trial count must be between 1 and grid size"));
        }
        let mut ids = (0..self.candidates.len()).collect::<Vec<_>>();
        Rng::from_seed(self.seed).shuffle(&mut ids);
        Ok(GridSearchCV::new(
            ids[..self.n_iter]
                .iter()
                .map(|&i| self.candidates[i].clone())
                .collect(),
            self.objective,
        ))
    }
    pub fn fit<Y: Clone, M: crate::Predict<Output = Y>>(
        &self,
        data: &Dataset<Y>,
        folds: &[Fold],
        train: impl FnMut(&Dataset<Y>, &P) -> Result<M>,
        score: impl FnMut(&[Y], &[Y]) -> Result<f64>,
    ) -> Result<SearchResult<P, M>> {
        self.sample()?.fit(data, folds, train, score)
    }
}
