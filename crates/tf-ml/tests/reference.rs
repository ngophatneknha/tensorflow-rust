//! Fixed reference outputs generated with scikit-learn 1.9.1.
//! These tests need no Python interpreter, network or external datasets.
//! The rows, target order and parameters here are also the reproduction inputs.
use tf_ml::{metrics::r2_score, preprocessing::*, *};

fn inputs() -> (Vec<Row>, Vec<Row>) {
    let x = [
        [0., 1.],
        [1., 2.],
        [1., 0.],
        [0., 3.],
        [3., 3.],
        [4., 2.],
        [5., 4.],
        [4., 5.],
    ];
    let query = [[0.5, 0.25], [1.9, 2.4], [2.1, 2.5], [3.6, 4.3]];
    (x.map(Vec::from).to_vec(), query.map(Vec::from).to_vec())
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&actual, &expected)) in a.iter().zip(b).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-12,
            "element {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn reference_probability_columns_are_sorted_by_class() -> Result<()> {
    let (x, q) = inputs();
    let y = [2, 2, 2, 2, 7, 7, 7, 7];
    let nb = GaussianNB::fit(&x, &y)?;
    assert_eq!(nb.classes(), [2, 7]);
    close(
        &nb.predict_proba(&q)?.concat(),
        &[
            0.9999999075477539,
            9.245224600178584e-08,
            0.7303843763606844,
            0.2696156236393157,
            0.2380452538987184,
            0.7619547461012812,
            4.1888439437818816e-10,
            0.9999999995811155,
        ],
    );
    let knn = KNeighborsClassifier::fit(&x, &y, 3)?;
    close(
        &knn.predict_proba(&q)?.concat(),
        &[1., 0., 2. / 3., 1. / 3., 1. / 3., 2. / 3., 0., 1.],
    );
    let tree = DecisionTreeClassifier::fit(&x, &y, Default::default())?;
    close(
        &tree.predict_proba(&q)?.concat(),
        &[1., 0., 1., 0., 0., 1., 0., 1.],
    );
    for result in [tree.predict(&q)?, nb.predict(&q)?, knn.predict(&q)?] {
        assert_eq!(result, [2, 2, 7, 7]);
    }
    Ok(())
}

#[test]
fn reference_least_squares_and_ridge() -> Result<()> {
    let (x, q) = inputs();
    let y = [2., 3., 1., 0., 6., 9., 11., 10.];
    let ols = LinearRegression::fit(&x, &y)?;
    close(
        ols.coefficients(),
        &[1.9765886287625418, 0.2959866220735785],
    );
    close(&[ols.intercept()], &[0.06270903010033457]);
    close(
        &ols.predict(&q)?,
        &[
            1.125,
            4.5285953177257525,
            4.953511705685619,
            8.451170568561873,
        ],
    );
    let ridge = LinearRegression::ridge(&x, &y, 1.5)?;
    close(
        ridge.coefficients(),
        &[1.8369418132611637, 0.37347767253044667],
    );
    close(&[ridge.intercept()], &[0.18318673883626513]);
    close(
        &ridge.predict(&q)?,
        &[
            1.1950270635994586,
            4.569722598105548,
            4.974458728010826,
            8.402131258457374,
        ],
    );
    close(
        &[r2_score(&y, &[0., 1., 2., 3., 4., 5., 6., 7.])?],
        &[0.4524714828897338],
    );
    Ok(())
}

#[test]
fn reference_scaling_and_clustering() -> Result<()> {
    let (x, q) = inputs();
    close(
        &StandardScaler::fit(&x)?.transform(&q)?.concat(),
        &[
            -0.9438798074485389,
            -1.5,
            -0.18877596148970782,
            -0.06666666666666672,
            -0.080903983495589,
            0.,
            0.7281358514603015,
            1.2,
        ],
    );
    close(
        &MinMaxScaler::fit(&x)?.transform(&q)?.concat(),
        &[0.1, 0.05, 0.38, 0.48, 0.42, 0.5, 0.72, 0.86],
    );
    // Reference initialized at x[0] and x[4]. Compare the converged solution,
    // not the implementation-specific random stream or cluster label order.
    let m = KMeans::fit(&x, 2, 42)?;
    let mut centers = m.centers().to_vec();
    centers.sort_by(|a, b| a[0].total_cmp(&b[0]));
    close(&centers.concat(), &[0.5, 1.5, 4., 3.5]);
    close(&[m.inertia()], &[13.]);
    assert!(m.iterations() > 0);
    Ok(())
}
