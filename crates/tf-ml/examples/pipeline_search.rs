//! Tune two hyperparameters on inner folds and evaluate the winner once.
use tf_ml::{datasets::load_iris, metrics::accuracy_score, model_selection::*, *};

fn main() -> Result<()> {
    let (train, holdout) = load_iris()?.stratified_split(0.2, 42)?;
    let folds = stratified_k_fold(train.targets(), 5, Some(42))?;
    let grid = [1, 2]
        .into_iter()
        .flat_map(|degree| [0.1, 1., 10.].map(|l2| (degree, l2)))
        .collect();
    let result = GridSearchCV::new(grid, Objective::Maximize).fit(
        &train,
        &folds,
        |d, &(degree, l2)| {
            Pipeline::fit(
                d.features(),
                d.targets(),
                &[
                    Step::Polynomial {
                        degree,
                        include_bias: false,
                    },
                    Step::Standardize,
                ],
                |x, y| {
                    LogisticRegression::fit(
                        x,
                        y,
                        LogisticOptions {
                            l2,
                            ..Default::default()
                        },
                    )
                },
            )
        },
        accuracy_score,
    )?;
    for t in &result.trials {
        println!(
            "degree={} l2={} validation={:.4} std={:.4}",
            t.params.0, t.params.1, t.mean, t.std_dev
        );
    }
    let pred = result.model.predict(holdout.features())?;
    println!(
        "selected={:?} refit={} holdout={} accuracy={:.4}",
        result.best().params,
        train.len(),
        holdout.len(),
        accuracy_score(holdout.targets(), &pred)?
    );
    Ok(())
}
