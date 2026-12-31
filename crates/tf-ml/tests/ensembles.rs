use tf_ml::{metrics::*, *};

#[test]
fn samme_first_vote_matches_weighted_error_and_rejects_chance() -> Result<()> {
    let x = [0., 1., 2., 3., 4.].map(|v| vec![v]);
    let y = [3, 3, 7, 7, 3];
    let m = AdaBoostClassifier::fit(&x, &y, 1, 0.5)?;
    assert_eq!(m.predict(&x)?, [3, 3, 7, 7, 7]);
    assert!((m.estimator_weights()[0] - 0.5 * 4_f64.ln()).abs() < 1e-12);
    let m = AdaBoostClassifier::fit(&x, &y, 12, 1.)?;
    assert_eq!(m.predict(&x)?, y);
    let constant = [vec![1.], vec![1.]];
    assert!(AdaBoostClassifier::fit(&constant, &[1, 2], 3, 1.).is_err());
    assert!(AdaBoostClassifier::fit(&x, &y, 0, 1.).is_err());
    assert!(AdaBoostClassifier::fit(&x, &y, 3, 0.).is_err());
    let perfect = AdaBoostClassifier::fit(&x, &[1, 1, 2, 2, 2], 20, 1.)?;
    assert_eq!(perfect.estimator_weights().len(), 1);
    Ok(())
}

#[test]
fn extra_trees_use_all_rows_and_are_schedule_independent() -> Result<()> {
    let x = [0., 1., 2., 3., 4.].map(|v| vec![v]);
    let y = [2, 2, 4, 4, 4];
    let opts = ForestOptions {
        trees: 1,
        tree: TreeOptions {
            max_depth: 0,
            min_samples_leaf: 1,
        },
        ..Default::default()
    };
    let m = ExtraTreesClassifier::fit(&x, &y, opts)?;
    assert_eq!(m.predict_proba(&x)?[0], [0.4, 0.6]);
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                ExtraTreesClassifier::fit(&x, &y, Default::default())?.predict_proba(&[vec![1.5]])
            })
    };
    let pred = run(1)?;
    assert_eq!(pred, run(4)?);
    assert!(pred[0][0] > 0. && pred[0][0] < 1.);
    Ok(())
}

#[test]
fn histogram_recovers_exact_partition_when_all_levels_fit_and_obeys_bin_budget() -> Result<()> {
    let x = [0., 1., 2., 3.].map(|v| vec![v]);
    let y = [1., 1., 3., 9.];
    let opts = BoostOptions {
        rounds: 1,
        learning_rate: 1.,
        ..Default::default()
    };
    let fit = |b| GradientBoostingRegressor::fit_histogram(&x, &y, opts, b);
    assert_eq!(fit(4)?.predict(&x)?, y);
    assert_eq!(fit(2)?.predict(&x)?, [1., 1., 6., 6.]);
    assert!(fit(1).is_err() && fit(257).is_err());
    let repeated = [0., 0., 0., 1., 1., 1.].map(|v| vec![v]);
    let y = [0, 0, 0, 1, 1, 1];
    let m = GradientBoostingClassifier::fit_histogram(&repeated, &y, opts, 2)?;
    assert_eq!(m.predict(&repeated)?, y);
    Ok(())
}

#[test]
fn multiclass_holdout_and_snapshot_parity() -> Result<()> {
    let d = datasets::load_iris()?;
    for seed in [7, 42, 100, 2026, 8192] {
        let (train, test) = d.stratified_split(0.2, seed)?;
        let (x, y) = (train.features(), train.targets());
        let q = test.features();
        let a = AdaBoostClassifier::fit(x, y, 100, 0.7)?;
        let e = ExtraTreesClassifier::fit(
            x,
            y,
            ForestOptions {
                seed,
                ..Default::default()
            },
        )?;
        let h = GradientBoostingClassifier::fit_histogram(x, y, Default::default(), 32)?;
        fn verify<M: ModelFile + Predict<Output = usize>>(
            m: &M,
            q: &[Row],
            y: &[usize],
        ) -> Result<f64> {
            let doc = serde_json::to_vec(m).unwrap();
            let restored: M = serde_json::from_slice(&doc).unwrap();
            let pred = m.predict(q)?;
            assert_eq!(pred, restored.predict(q)?);
            accuracy_score(y, &pred)
        }
        let scores = [
            verify(&a, q, test.targets())?,
            verify(&e, q, test.targets())?,
            verify(&h, q, test.targets())?,
        ];
        println!("seed={seed} SAMME, extra trees, histogram {scores:?}");
        assert!(scores.into_iter().all(|v| v >= 0.8));
    }
    Ok(())
}
