use tf_ml::{metrics::*, model_selection::*, preprocessing::*, *};

#[test]
fn missing_values_are_opt_in_and_statistics_are_training_only() -> Result<()> {
    let n = f64::NAN;
    let x = vec![
        vec![n, 4.],
        vec![1., 1.],
        vec![5., 2.],
        vec![5., n],
        vec![9., 3.],
    ];
    assert!(Dataset::new(x.clone(), vec![1; 5]).is_err());
    for (method, expected) in [
        (ImputeStrategy::Mean, vec![5., 2.5]),
        (ImputeStrategy::Median, vec![5., 2.5]),
        (ImputeStrategy::MostFrequent, vec![5., 1.]),
        (ImputeStrategy::Constant(-2.), vec![-2., -2.]),
    ] {
        let m = SimpleImputer::fit(&x, method)?;
        assert_eq!(m.statistics(), expected);
        assert_eq!(
            m.transform(&[vec![n, n], vec![99., 2.]])?,
            [expected, vec![99., 2.]]
        );
        assert!(m.transform(&[vec![1.]]).is_err());
    }
    let empty = [vec![n]];
    assert!(SimpleImputer::fit(&empty, ImputeStrategy::Mean).is_err());
    assert!(SimpleImputer::fit(&empty, ImputeStrategy::Constant(n)).is_err());
    assert!(SimpleImputer::fit(&[vec![f64::INFINITY]], ImputeStrategy::Median).is_err());
    assert_eq!(
        SimpleImputer::fit(&[vec![2.], vec![7.], vec![3.]], ImputeStrategy::Median)?.statistics(),
        [3.]
    );
    Ok(())
}

#[test]
fn one_hot_retains_order_handles_unknown_and_signed_zero() -> Result<()> {
    let x = [vec![3., 7., 1.], vec![-0., 8., 2.], vec![0., 9., 1.]];
    let enc = OneHotEncoder::fit(&x, &[2, 0], UnknownCategory::Ignore)?;
    assert_eq!(enc.transform(&x)?[0], [0., 1., 7., 1., 0.]);
    assert_eq!(
        enc.transform(&[vec![0., 10., 9.]])?[0],
        [1., 0., 10., 0., 0.]
    );
    let strict = OneHotEncoder::fit(&x, &[2], UnknownCategory::Error)?;
    assert!(strict.transform(&[vec![0., 1., 3.]]).is_err());
    for cols in [vec![3], vec![1, 1], vec![]] {
        assert!(OneHotEncoder::fit(&x, &cols, UnknownCategory::Error).is_err());
    }
    Ok(())
}

#[test]
fn polynomial_basis_matches_explicit_monomials_and_bounds_growth() -> Result<()> {
    let x = [vec![2., -3.]];
    let m = PolynomialFeatures::fit(&x, 3, true)?;
    assert_eq!(
        m.transform(&x)?[0],
        [1., 2., -3., 4., -6., 9., 8., -12., 18., -27.]
    );
    assert_eq!(PolynomialFeatures::fit(&x, 1, false)?.transform(&x)?, x);
    for degree in [0, usize::MAX] {
        assert!(PolynomialFeatures::fit(&x, degree, false).is_err());
    }
    assert!(PolynomialFeatures::fit(&[vec![1.; 500]], 5, false).is_err());
    assert!(m.transform(&[vec![1e300, 0.]]).is_err());
    Ok(())
}

#[test]
fn pipeline_roundtrip_validates_each_step_and_recovers_polynomial() -> Result<()> {
    let x = (-6..=6).map(|i| vec![i as f64]).collect::<Vec<_>>();
    let y = x.iter().map(|r| 2. + r[0] - r[0] * r[0]).collect::<Row>();
    let steps = [
        Step::Polynomial {
            degree: 2,
            include_bias: false,
        },
        Step::Standardize,
        Step::Pca(2),
    ];
    let pipe = Pipeline::fit(&x, &y, &steps, LinearRegression::fit)?;
    let q = [vec![2.5], vec![-3.5]];
    let pred = pipe.predict(&q)?;
    assert!(mean_squared_error(&[-1.75, -13.75], &pred)? < 1e-20);
    let path = std::env::temp_dir().join(format!("pipeline-{}.json", std::process::id()));
    pipe.save(&path)?;
    let loaded = Pipeline::<LinearRegression>::load(&path)?;
    std::fs::remove_file(path).unwrap();
    assert_eq!(loaded.predict(&q)?, pred);
    let mut raw = serde_json::to_value(&pipe).unwrap();
    raw["features"]["steps"].as_array_mut().unwrap().remove(0);
    assert!(serde_json::from_value::<Pipeline<LinearRegression>>(raw).is_err());
    assert!(pipe.predict(&[vec![1., 2.]]).is_err());
    Ok(())
}

#[test]
fn stratification_preserves_partition_and_balances_uneven_groups() -> Result<()> {
    let y = [
        9, 4, 4, 4, 4, 4, 4, 4, 9, 9, 9, 9, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    ];
    for seed in 0..30 {
        let folds = stratified_k_fold(&y, 4, Some(seed))?;
        assert_eq!(folds, stratified_k_fold(&y, 4, Some(seed))?);
        let mut seen = [0; 21];
        for f in folds {
            assert!((5..=6).contains(&f.test.len()));
            for c in [2, 4, 9] {
                let n = y.iter().filter(|&&a| a == c).count();
                let size = f.test.iter().filter(|&&i| y[i] == c).count();
                assert!((n / 4..=n.div_ceil(4)).contains(&size));
            }
            for i in f.test {
                assert!(!f.train.contains(&i));
                seen[i] += 1;
            }
        }
        assert_eq!(seen, [1; 21]);
    }
    assert!(stratified_k_fold(&y, 6, None).is_err());
    assert!(k_fold(usize::MAX, 2, None).is_err());
    Ok(())
}

#[test]
fn grid_search_refits_once_and_excludes_validation_statistics() -> Result<()> {
    let d = Dataset::with_missing(
        vec![vec![f64::NAN], vec![1.], vec![10.], vec![20.]],
        vec![0., 1., 10., 20.],
    )?;
    let mut observed = Vec::new();
    let folds = k_fold(d.len(), 2, None)?;
    let result = GridSearchCV::new(vec![0.1, 1.], Objective::Minimize).fit(
        &d,
        &folds,
        |t, alpha| {
            let pipe = Pipeline::fit(
                t.features(),
                t.targets(),
                &[Step::Impute(ImputeStrategy::Mean)],
                |x, y| LinearRegression::ridge(x, y, *alpha),
            )?;
            observed.push(pipe.features().transform(&[vec![f64::NAN]])?[0][0]);
            Ok(pipe)
        },
        mean_squared_error,
    )?;
    assert_eq!(&observed[..4], [15., 1., 15., 1.]);
    assert_eq!(observed[4], 31. / 3.);
    assert_eq!(result.trials.len(), 2);
    assert!(result.best().mean <= result.trials[1 - result.best_index].mean);
    Ok(())
}

#[test]
fn seeded_search_no_replacement_reuses_folds_and_rejects_leaks() -> Result<()> {
    let d = datasets::load_iris()?;
    let (train, test) = d.stratified_split(0.2, 123)?;
    let folds = stratified_k_fold(train.targets(), 5, Some(123))?;
    let fit = |d: &Dataset<usize>, k: &usize| {
        Pipeline::fit(d.features(), d.targets(), &[Step::MinMax], |x, y| {
            KNeighborsClassifier::fit(x, y, *k)
        })
    };
    let search = RandomizedSearchCV::new((1..10).collect(), 4, 42, Objective::Maximize);
    let a = search.fit(&train, &folds, fit, accuracy_score)?;
    let b = search.fit(&train, &folds, fit, accuracy_score)?;
    assert_eq!(a.trials, b.trials);
    assert_eq!(
        a.trials
            .iter()
            .map(|t| t.params)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4
    );
    assert!(a
        .trials
        .iter()
        .all(|t| t.scores.len() == 5 && t.mean <= a.best().mean));
    assert!(accuracy_score(test.targets(), &a.model.predict(test.features())?)? > 0.8);
    let mut bad = folds.clone();
    bad[0].train[0] = bad[0].test[0];
    assert!(search.fit(&train, &bad, fit, accuracy_score).is_err());
    assert!(search
        .fit(&train, &folds, fit, |_, _| Ok(f64::NAN))
        .is_err());
    assert!(RandomizedSearchCV::new(vec![1], 2, 42, Objective::Maximize)
        .fit(&train, &folds, fit, accuracy_score)
        .is_err());
    Ok(())
}

#[test]
fn scaling_matches_scalar_arithmetic_for_tails_and_parallel_batches() -> Result<()> {
    for p in [1, 3, 4, 5, 8, 17, 65] {
        let n = if p == 65 { 4100 } else { 64 };
        let rows = (0..n)
            .map(|i| {
                (0..p)
                    .map(|j| ((i * j + 17 * i + j) % 413) as f64 / 7.)
                    .collect::<Row>()
            })
            .collect::<Vec<_>>();
        let s = StandardScaler::fit(&rows)?;
        let scaled = s.transform(&rows)?;
        let restored = s.inverse_transform(&scaled)?;
        for i in 0..n {
            for j in 0..p {
                assert_eq!(scaled[i][j], (rows[i][j] - s.mean()[j]) / s.scale()[j]);
                assert_eq!(restored[i][j], scaled[i][j] * s.scale()[j] + s.mean()[j]);
            }
        }
    }
    Ok(())
}

#[test]
fn fold_diagnostics_ties_and_incomplete_partitions() -> Result<()> {
    let d = Dataset::new(
        vec![vec![1.], vec![2.], vec![3.], vec![4.]],
        vec![1, 2, 1, 2],
    )?;
    let folds = k_fold(4, 2, None)?;
    let fit =
        |t: &Dataset<usize>, k: &usize| KNeighborsClassifier::fit(t.features(), t.targets(), *k);
    let search = GridSearchCV::new(vec![2, 1], Objective::Maximize);
    let result = search.fit(&d, &folds, fit, |y, _| Ok(if y[0] == 1 { 1. } else { 0. }))?;
    assert_eq!(result.best().params, 2);
    assert_eq!(result.best().std_dev, 0.);
    assert!(GridSearchCV::new(vec![], Objective::Minimize)
        .fit(&d, &folds, fit, accuracy_score)
        .is_err());
    assert!(search
        .fit(
            &d,
            &[folds[0].clone(), folds[0].clone()],
            fit,
            accuracy_score
        )
        .is_err());
    let mut bad = folds.clone();
    bad[0].test.pop();
    assert!(search.fit(&d, &bad, fit, accuracy_score).is_err());
    assert!(search.fit(&d, &[], fit, accuracy_score).is_err());
    let bad = GridSearchCV::new(vec![3], Objective::Maximize)
        .fit(&d, &folds, fit, accuracy_score)
        .unwrap_err();
    assert!(bad.to_string().contains("candidate 1, fold 1"));
    Ok(())
}

#[test]
fn withheld_category_and_an_extreme_value_do_not_enter_fold_state() -> Result<()> {
    let d = Dataset::new(
        vec![vec![1., 1.], vec![1., 3.], vec![9., 998.], vec![9., 1000.]],
        vec![1, 2, 1, 2],
    )?;
    let folds = k_fold(4, 2, None)?;
    let mut runs = 0;
    let search = GridSearchCV::new(vec![1], Objective::Maximize);
    let result = search.fit_with(
        &d,
        &folds,
        |t, _| {
            FeaturePipeline::fit(
                t.features(),
                &[
                    Step::OneHot {
                        columns: vec![0],
                        unknown: UnknownCategory::Ignore,
                    },
                    Step::Standardize,
                ],
            )
        },
        |m, v| {
            assert_eq!(m.output_width()?, 2);
            let out = m.transform(v.features())?;
            assert_eq!(out[0][0], -1.);
            assert!(out[0][1].abs() > 900.);
            runs += 1;
            Ok(out[0][1].signum())
        },
    )?;
    assert_eq!(runs, 2);
    assert_eq!(result.best().mean, 0.);
    assert_eq!(result.best().std_dev, 1.);
    assert_eq!(result.model.output_width()?, 3);
    Ok(())
}

#[test]
fn malformed_feature_snapshots_and_empty_input_fail_safely() -> Result<()> {
    let x = [vec![1.], vec![2.]];
    let m = FeaturePipeline::fit(
        &x,
        &[
            Step::Impute(ImputeStrategy::Median),
            Step::OneHot {
                columns: vec![0],
                unknown: UnknownCategory::Error,
            },
        ],
    )?;
    assert!(m.accepts_missing());
    let mut raw = serde_json::to_value(&m).unwrap();
    raw["steps"][1]["OneHot"]["levels"][0] = serde_json::json!([2, 1]);
    assert!(serde_json::from_value::<FeaturePipeline>(raw).is_err());
    assert!(FeaturePipeline::fit(&[], &[]).is_err());
    assert!(FeaturePipeline::fit(&[vec![f64::NAN]], &[]).is_err());
    assert!(
        datasets::from_csv_with_missing("v,y\nNaN,1", true, |s| s.parse::<usize>().ok()).is_err()
    );
    assert!(Dataset::with_missing(vec![vec![f64::INFINITY]], vec![1]).is_err());
    Ok(())
}

/// Independent closed form for each one-dimensional ridge fit. The only
/// observation rule shared with the pipeline is which rows the fold holds out.
#[test]
fn one_hundred_splits_match_closed_form_ridge_with_fold_local_imputation() -> Result<()> {
    let x = (0..23)
        .map(|i| vec![if i % 6 == 0 { f64::NAN } else { i as f64 - 11. }])
        .collect();
    let y = (0..23)
        .map(|i| ((i * 17) % 13) as f64 + 0.3 * i as f64)
        .collect();
    let d = Dataset::with_missing(x, y)?;
    let mut worst = 0_f64;
    for seed in 0..100 {
        let folds = k_fold(d.len(), 5, Some(seed))?;
        let grid = GridSearchCV::new(vec![0., 1., 20.], Objective::Minimize);
        let result = grid.fit(
            &d,
            &folds,
            |t, &alpha| {
                Pipeline::fit(
                    t.features(),
                    t.targets(),
                    &[Step::Impute(ImputeStrategy::Mean), Step::Standardize],
                    |x, y| LinearRegression::ridge(x, y, alpha),
                )
            },
            mean_squared_error,
        )?;
        for trial in &result.trials {
            for (f, score) in folds.iter().zip(&trial.scores) {
                let n = f.train.len() as f64;
                let known = f
                    .train
                    .iter()
                    .map(|&i| d.features()[i][0])
                    .filter(|x| x.is_finite())
                    .collect::<Row>();
                let mean = known.iter().sum::<f64>() / known.len() as f64;
                let sd = (known.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
                let z = |i: usize| {
                    let x = d.features()[i][0];
                    if x.is_nan() {
                        0.
                    } else {
                        (x - mean) / sd
                    }
                };
                let intercept = f.train.iter().map(|&i| d.targets()[i]).sum::<f64>() / n;
                let slope = f
                    .train
                    .iter()
                    .map(|&i| z(i) * (d.targets()[i] - intercept))
                    .sum::<f64>()
                    / (n + trial.params);
                let expected = f
                    .test
                    .iter()
                    .map(|&i| (d.targets()[i] - intercept - slope * z(i)).powi(2))
                    .sum::<f64>()
                    / f.test.len() as f64;
                worst = worst.max((score - expected).abs());
            }
        }
    }
    println!("1500 fold scores vs closed form, max absolute difference {worst:e}");
    assert!(worst < 1e-10);
    Ok(())
}
