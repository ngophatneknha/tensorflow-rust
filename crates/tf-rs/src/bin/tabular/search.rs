//! The outer holdout never enters these functions.
use super::*;
use tf_rs::ml::model_selection::*;

impl Options {
    pub(super) fn read_csv<Y>(
        &self,
        text: &str,
        label: impl FnMut(&str) -> Option<Y>,
    ) -> Result<Dataset<Y>> {
        if self.impute.is_some() {
            from_csv_with_missing(text, self.header, label)
        } else {
            from_csv(text, self.header, label)
        }
    }
    pub(super) fn steps(&self) -> Vec<Step> {
        let mut steps = vec![];
        if let Some(s) = self.impute {
            steps.push(Step::Impute(s));
        }
        if !self.one_hot.is_empty() {
            steps.push(Step::OneHot {
                columns: self.one_hot.clone(),
                unknown: UnknownCategory::Ignore,
            });
        }
        if let Some(degree) = self.degree {
            steps.push(Step::Polynomial {
                degree,
                include_bias: false,
            });
        }
        steps
    }
    pub(super) fn validate_search(&self) -> Outcome<()> {
        if let Some(grid) = &self.grid {
            for &p in grid {
                let valid = match self.model.as_str() {
                    "knn" => p >= 1. && p.fract() == 0. && p < usize::MAX as f64,
                    "logistic" | "svm" | "svm-rbf" => p > 0.,
                    "ridge" => p >= 0.,
                    _ => return Err("--grid supports knn, logistic, svm, svm-rbf and ridge".into()),
                };
                if !p.is_finite() || !valid {
                    return Err(format!("invalid parameter {p} for {}", self.model).into());
                }
            }
        } else if self.folds.is_some() || self.trials.is_some() {
            return Err("--folds and --trials require --grid".into());
        }
        Ok(())
    }
    fn search(&self, grid: Row, objective: Objective) -> Result<GridSearchCV<f64>> {
        if let Some(n) = self.trials {
            RandomizedSearchCV::new(grid, n, self.seed, objective).sample()
        } else {
            Ok(GridSearchCV::new(grid, objective))
        }
    }
    fn candidate(&self, p: f64) -> Self {
        Self {
            parameter: Some(p),
            ..self.clone()
        }
    }
    pub(super) fn classifier(
        &self,
        d: &Dataset<usize>,
        names: Vec<String>,
        columns: Option<Vec<String>>,
    ) -> Outcome<Bundle> {
        let Some(grid) = &self.grid else {
            return Bundle::fit_classifier(d, names, columns, self);
        };
        let folds = stratified_k_fold(d.targets(), self.folds.unwrap_or(5), Some(self.seed))?;
        let result = self.search(grid.clone(), Objective::Maximize)?.fit_with(
            d,
            &folds,
            |t, &p| {
                Bundle::fit_classifier(t, names.clone(), columns.clone(), &self.candidate(p))
                    .map_err(|e| TfError::InvalidArgument(e.to_string()))
            },
            |m, v| {
                let Output::Labels(y) = m.predict(v.features())? else {
                    return Err(TfError::InvalidArgument("expected classifier".into()));
                };
                accuracy_score(v.targets(), &y)
            },
        )?;
        Ok(report(result, "accuracy", d.len()))
    }
    pub(super) fn regressor(
        &self,
        d: &Dataset<f64>,
        columns: Option<Vec<String>>,
    ) -> Result<Bundle> {
        let Some(grid) = &self.grid else {
            return Bundle::fit_regressor(d, columns, self);
        };
        let folds = k_fold(d.len(), self.folds.unwrap_or(5), Some(self.seed))?;
        let result = self.search(grid.clone(), Objective::Minimize)?.fit_with(
            d,
            &folds,
            |t, &p| Bundle::fit_regressor(t, columns.clone(), &self.candidate(p)),
            |m, v| {
                let Output::Values(y) = m.predict(v.features())? else {
                    return Err(TfError::InvalidArgument("expected regressor".into()));
                };
                mean_squared_error(v.targets(), &y)
            },
        )?;
        Ok(report(result, "mse", d.len()))
    }
}
fn report(result: SearchResult<f64, Bundle>, metric: &str, n: usize) -> Bundle {
    for t in &result.trials {
        println!(
            "cv_candidate={} metric={metric} mean={:.8} std={:.8} folds={:?}",
            t.params, t.mean, t.std_dev, t.scores
        );
    }
    println!("cv_best={} refit={n}", result.best().params);
    result.model
}
