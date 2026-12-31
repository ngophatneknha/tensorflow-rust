//! Supervised and unsupervised learning on row-major f64 data.
//! Use [Dataset::with_missing] and [Step::Impute] to handle missing values.
//! Fit [Pipeline] inside [model_selection::GridSearchCV] to keep validation rows
//! out of the preprocessing statistics.
//!
//! ```
//! use tf_ml::{datasets::load_iris, metrics::accuracy_score, RandomForestClassifier};
//! # fn main() -> tf_ml::Result<()> {
//! let (train, test) = load_iris()?.stratified_split(0.2, 42)?;
//! let forest = RandomForestClassifier::fit(train.features(), train.targets(), Default::default())?;
//! let predicted = forest.predict(test.features())?;
//! assert!(accuracy_score(test.targets(), &predicted)? > 0.8);
//! # Ok(())
//! # }
//! ```
#![forbid(unsafe_code)]
mod ada;
pub use ada::AdaBoostClassifier;
pub use tree::ExtraTreesClassifier;
mod bayes;
mod boost;
mod logistic;
mod pca;
mod svm;
pub use boost::{BoostOptions, GradientBoostingClassifier, GradientBoostingRegressor};
pub use logistic::{LogisticOptions, LogisticRegression};
pub use pca::Pca;
pub use svm::{Kernel, SvmClassifier, SvmOptions};
mod cluster;
mod clustering;
pub use clustering::{agglomerative, dbscan, GaussianMixture, Linkage};
pub mod datasets;
mod features;
mod linear;
pub mod metrics;
pub mod model_selection;
mod persistence;
mod pipeline;
pub use persistence::ModelFile;
pub use pipeline::{FeaturePipeline, Pipeline, Step};
mod neighbors;
pub mod preprocessing;
mod tree;
pub use bayes::GaussianNB;
pub use cluster::KMeans;
pub use datasets::Dataset;
pub use linear::LinearRegression;
pub use neighbors::KNeighborsClassifier;
pub use tf_core::{Result, TfError};
pub use tree::{DecisionTreeClassifier, ForestOptions, RandomForestClassifier, TreeOptions};

/// A sample is a row of feature values.
pub type Row = Vec<f64>;

pub(crate) fn invalid(message: impl Into<String>) -> TfError {
    TfError::InvalidArgument(message.into())
}

fn width(x: &[Row]) -> Result<usize> {
    let p = x.first().map_or(0, Vec::len);
    if p == 0 {
        return Err(invalid("expected nonempty rows and columns"));
    }
    check(x, p)?;
    Ok(p)
}

fn check(x: &[Row], p: usize) -> Result<()> {
    for (i, row) in x.iter().enumerate() {
        if row.len() != p {
            return Err(invalid(format!(
                "row {i} has {} columns, expected {p}",
                row.len()
            )));
        }
        if let Some(j) = row.iter().position(|v| !v.is_finite()) {
            return Err(invalid(format!("non-finite number at row {i}, column {j}")));
        }
    }
    Ok(())
}

fn paired<T, U>(x: &[T], y: &[U]) -> Result<()> {
    if x.is_empty() || x.len() != y.len() {
        return Err(invalid(format!(
            "expected equal nonzero sample counts, got {} and {}",
            x.len(),
            y.len()
        )));
    }
    Ok(())
}

fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(invalid("non-finite result, check input scale"))
    }
}

fn classes(y: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut labels = y.to_vec();
    labels.sort_unstable();
    labels.dedup();
    let encoded = y
        .iter()
        .map(|v| labels.binary_search(v).expect("label just indexed"))
        .collect();
    (labels, encoded)
}

fn most_likely(labels: &[usize], votes: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..votes.len() {
        if votes[i] > votes[best] {
            best = i;
        }
    }
    labels[best]
}

/// Shared inference interface for composing fitted models.
pub trait Predict {
    type Output;
    fn predict(&self, x: &[Row]) -> Result<Vec<Self::Output>>;
}

macro_rules! predictor {
    ($model:ty, $output:ty) => {
        impl Predict for $model {
            type Output = $output;
            fn predict(&self, x: &[Row]) -> Result<Vec<Self::Output>> {
                self.predict(x)
            }
        }
    };
}
predictor!(AdaBoostClassifier, usize);
predictor!(ExtraTreesClassifier, usize);
predictor!(LinearRegression, f64);
predictor!(RandomForestClassifier, usize);
predictor!(DecisionTreeClassifier, usize);
predictor!(GaussianNB, usize);
predictor!(KNeighborsClassifier, usize);
predictor!(KMeans, usize);
predictor!(GaussianMixture, usize);
predictor!(LogisticRegression, usize);
predictor!(SvmClassifier, usize);
predictor!(GradientBoostingClassifier, usize);
predictor!(GradientBoostingRegressor, f64);
