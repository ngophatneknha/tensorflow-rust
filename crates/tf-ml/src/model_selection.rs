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

/// Each row is held out once. Pass None to keep the original order.
pub fn k_fold(n: usize, k: usize, seed: Option<u64>) -> Result<Vec<Fold>> {
    if k < 2 || k > n {
        return Err(invalid("fold count must be between 2 and the sample count"));
    }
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
