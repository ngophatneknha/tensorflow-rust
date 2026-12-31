use tf_ml::{metrics::*, model_selection::*, preprocessing::*, *};

#[test]
fn iris_holdout_and_forest() -> Result<()> {
    let iris = datasets::load_iris()?;
    assert_eq!(iris.features().len(), 150);
    assert_eq!(iris.features()[34], [4.9, 3.1, 1.5, 0.2]);
    let (train, test) = iris.stratified_split(0.2, 42)?;
    assert_eq!(train.len(), 120);
    for class in 0..3 {
        assert_eq!(test.targets().iter().filter(|&&v| v == class).count(), 10);
    }
    let options = ForestOptions {
        trees: 64,
        seed: 42,
        ..Default::default()
    };
    let model = RandomForestClassifier::fit(train.features(), train.targets(), options)?;
    let pred = model.predict(test.features())?;
    let score = accuracy_score(test.targets(), &pred)?;
    assert!(score >= 0.85, "unexpected score {score}");
    let p = model.predict_proba(test.features())?;
    assert_eq!(p.len(), 30);
    for row in &p {
        assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    assert_eq!(
        p,
        RandomForestClassifier::fit(train.features(), train.targets(), options)?
            .predict_proba(test.features())?
    );
    assert_eq!(test, iris.stratified_split(0.2, 42)?.1);
    Ok(())
}

#[test]
fn scaling_uses_only_training_rows() -> Result<()> {
    let x = vec![vec![1., 5.], vec![3., 5.]];
    let scaler = StandardScaler::fit(&x)?;
    assert_eq!(scaler.mean(), [2., 5.]);
    assert_eq!(scaler.scale(), [1., 1.]);
    assert_eq!(scaler.transform(&[vec![101., 6.]])?, [vec![99., 1.]]);
    assert_eq!(scaler.inverse_transform(&scaler.transform(&x)?)?, x);
    let mm = MinMaxScaler::fit(&x)?;
    assert_eq!(mm.transform(&x)?, [vec![0., 0.], vec![1., 0.]]);
    assert_eq!(mm.inverse_transform(&mm.transform(&x)?)?, x);
    assert!(scaler.transform(&[vec![1.]]).is_err());
    assert!(StandardScaler::fit(&[vec![f64::NAN]]).is_err());
    assert!(MinMaxScaler::fit(&[vec![1.], vec![]]).is_err());
    Ok(())
}

#[test]
fn split_never_separates_labels_or_leaks_rows() -> Result<()> {
    let d = Dataset::new(
        (0..17).map(|i| vec![i as f64]).collect(),
        (0..17).collect::<Vec<usize>>(),
    )?;
    let (a, b) = d.train_test_split(0.25, 123)?;
    assert_eq!(b.len(), 5);
    let mut all = a.targets().to_vec();
    all.extend(b.targets());
    all.sort();
    assert_eq!(all, (0..17).collect::<Vec<_>>());
    for data in [a, b] {
        for (row, &label) in data.features().iter().zip(data.targets()) {
            assert_eq!(row[0] as usize, label);
        }
    }
    let folds = k_fold(17, 5, Some(99))?;
    let mut visits = vec![0; 17];
    for fold in folds {
        assert_eq!(fold.test.len() + fold.train.len(), 17);
        for i in fold.test {
            assert!(!fold.train.contains(&i));
            visits[i] += 1;
        }
    }
    assert_eq!(visits, vec![1; 17]);
    for bad in [0., -0.1, 1., f64::NAN] {
        assert!(d.train_test_split(bad, 42).is_err());
    }
    assert!(d.stratified_split(0.2, 0).is_err());
    assert!(k_fold(3, 4, None).is_err());
    Ok(())
}

#[test]
fn sparse_labels_and_metrics() -> Result<()> {
    let (actual, pred) = ([3, 3, 9, 9], [3, 9, 9, 9]);
    let report = classification_report(&actual, &pred)?;
    assert_eq!(report.labels, [3, 9]);
    assert_eq!(report.confusion, [vec![1, 1], vec![0, 2]]);
    assert_eq!(report.precision, [1., 2. / 3.]);
    assert_eq!(report.recall, [0.5, 1.]);
    assert!((report.macro_f1 - 11. / 15.).abs() < 1e-12);
    assert_eq!(accuracy_score(&actual, &pred)?, 0.75);
    assert!(accuracy_score(&[], &[]).is_err());
    assert!(mean_squared_error(&[1., 2.], &[1.]).is_err());
    assert_eq!(mean_absolute_error(&[1., 3.], &[2., 1.])?, 1.5);
    assert_eq!(mean_squared_error(&[1., 3.], &[2., 1.])?, 2.5);
    assert_eq!(r2_score(&[1., 3.], &[1., 3.])?, 1.);
    Ok(())
}
