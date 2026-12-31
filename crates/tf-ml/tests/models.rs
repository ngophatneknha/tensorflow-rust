use tf_core::Tensor;
use tf_ml::{datasets::*, metrics::*, model_selection::*, preprocessing::*, *};

#[test]
fn forest_schedule_and_bootstrap_are_reproducible() -> Result<()> {
    let d = load_iris()?;
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                RandomForestClassifier::fit(
                    d.features(),
                    d.targets(),
                    ForestOptions {
                        trees: 25,
                        seed: 8192,
                        ..Default::default()
                    },
                )?
                .predict_proba(d.features())
            })
    };
    assert_eq!(run(1)?, run(4)?);
    Ok(())
}

#[test]
fn tree_boundaries_and_constant_features() -> Result<()> {
    let x = vec![vec![0.], vec![1.], vec![1.], vec![2.]];
    let y = [2, 5, 5, 2];
    let tree = DecisionTreeClassifier::fit(&x, &y, Default::default())?;
    assert_eq!(tree.classes(), [2, 5]);
    assert_eq!(tree.predict(&x)?, y);
    let leaf = DecisionTreeClassifier::fit(
        &x,
        &y,
        TreeOptions {
            max_depth: 0,
            min_samples_leaf: 1,
        },
    )?;
    assert_eq!(leaf.predict_proba(&x)?[0], [0.5, 0.5]);
    assert_eq!(leaf.predict(&x)?, [2; 4]);
    let one = DecisionTreeClassifier::fit(&[vec![2.]; 1], &[99], Default::default())?;
    assert_eq!(one.predict(&[vec![3.]])?, [99]);
    let adjacent = vec![vec![1.], vec![1. + f64::EPSILON]];
    assert_eq!(
        DecisionTreeClassifier::fit(&adjacent, &[1, 2], Default::default())?.predict(&adjacent)?,
        [1, 2]
    );
    assert!(tree.predict(&[vec![]]).is_err());
    for opts in [
        ForestOptions {
            trees: 0,
            ..Default::default()
        },
        ForestOptions {
            max_features: Some(2),
            ..Default::default()
        },
    ] {
        assert!(RandomForestClassifier::fit(&x, &y, opts).is_err());
    }
    assert!(DecisionTreeClassifier::fit(
        &x,
        &y,
        TreeOptions {
            max_depth: 65,
            min_samples_leaf: 1
        }
    )
    .is_err());
    Ok(())
}

#[test]
fn csv_and_tensor_bridge() -> Result<()> {
    let d = from_csv("a,b,label\n1,3,8\n2,4,9", true, |v| v.parse::<usize>().ok())?;
    let t = d.to_tensor()?;
    assert_eq!(t.dims(), [2, 2]);
    let d2 = Dataset::from_tensor(&t.transpose()?, vec![8, 9])?;
    assert_eq!(d2.features(), [vec![1., 2.], vec![3., 4.]]);
    assert!(Dataset::from_tensor(&Tensor::scalar(1.), vec![0]).is_err());
    for text in ["", "1,2,no", "2,NaN,0", "x,3,0", "1,2,3\n1,2", "1"] {
        assert!(from_csv(text, false, |v| v.parse::<usize>().ok()).is_err());
    }
    assert!(d.select(&[2]).is_err());
    assert!(d.select(&[]).is_err());
    Ok(())
}

#[test]
fn stratification_handles_uneven_class_sizes() -> Result<()> {
    for fraction in [0.2, 0.5, 0.8] {
        let mut labels = vec![999; 16];
        labels.extend([1, 1, 2, 2]);
        let d = Dataset::new(vec![vec![1.]; 20], labels)?;
        let (a, b) = d.stratified_split(fraction, 8)?;
        assert_eq!(b.len(), (20. * fraction).ceil() as usize);
        for c in [1, 2, 999] {
            assert!(a.targets().contains(&c) && b.targets().contains(&c));
        }
    }
    Ok(())
}

#[test]
fn neighbors_and_gaussian_classifier() -> Result<()> {
    let d = load_iris()?;
    let scores = cross_validate(&d, 5, Some(42), |a, b| {
        let pipeline = Standardized::fit(a.features(), a.targets(), |x, y| {
            KNeighborsClassifier::fit(x, y, 5)
        })?;
        accuracy_score(b.targets(), &pipeline.predict(b.features())?)
    })?;
    assert!(scores.iter().sum::<f64>() / 5. > 0.9);
    let x = vec![vec![0.], vec![2.]];
    let knn = KNeighborsClassifier::fit(&x, &[7, 3], 2)?;
    assert_eq!(knn.classes(), [3, 7]);
    assert_eq!(knn.predict(&x)?, [3, 3]);
    assert_eq!(knn.predict_proba(&x)?[0], [0.5, 0.5]);
    assert!(KNeighborsClassifier::fit(&x, &[0, 1], 0).is_err());
    assert!(KNeighborsClassifier::fit(&x, &[0, 1], 3).is_err());
    let bayes = GaussianNB::fit(d.features(), d.targets())?;
    assert!(accuracy_score(d.targets(), &bayes.predict(d.features())?)? > 0.9);
    for p in bayes.predict_proba(d.features())? {
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-10);
    }
    assert_eq!(GaussianNB::fit(&[vec![0.]; 1], &[5])?.predict(&x)?, [5, 5]);
    Ok(())
}

#[test]
fn least_squares_and_ridge() -> Result<()> {
    let x = vec![vec![0., 1.], vec![1., 1.], vec![2., 0.], vec![3., 1.]];
    let y = [4., 6., 5., 10.];
    let model = LinearRegression::fit(&x, &y)?;
    for (v, w) in model.coefficients().iter().zip([2., 3.]) {
        assert!((v - w).abs() < 1e-10);
    }
    assert!((model.intercept() - 1.).abs() < 1e-10);
    assert!(root_mean_squared_error(&y, &model.predict(&x)?)? < 1e-9);
    let singular = vec![vec![1., 1.], vec![2., 2.], vec![3., 3.]];
    assert!(LinearRegression::fit(&singular, &[1., 2., 3.]).is_err());
    let ridge = LinearRegression::ridge(&singular, &[1., 2., 3.], 1.)?;
    assert!((ridge.coefficients()[0] - 0.4).abs() < 1e-10);
    assert!(LinearRegression::ridge(&x, &y, -1.).is_err());
    assert!(LinearRegression::fit(&x, &[f64::INFINITY; 4]).is_err());
    assert_eq!(r2_score(&[1., 1.], &[1., 2.])?, 0.);
    Ok(())
}

#[test]
fn kmeans_separates_and_handles_duplicates() -> Result<()> {
    let x = vec![vec![0.], vec![2.], vec![10.], vec![12.]];
    let m = KMeans::fit(&x, 2, 42)?;
    let p = m.predict(&x)?;
    assert_eq!(p[0], p[1]);
    assert_eq!(p[2], p[3]);
    assert_ne!(p[1], p[2]);
    assert_eq!(m.inertia(), 4.);
    assert_eq!(m.centers(), KMeans::fit(&x, 2, 42)?.centers());
    assert!(KMeans::fit(&[vec![0.], vec![0.]], 2, 0).is_err());
    assert!(KMeans::fit(&x, 0, 0).is_err());
    assert!(KMeans::fit(&x, 5, 0).is_err());
    Ok(())
}
