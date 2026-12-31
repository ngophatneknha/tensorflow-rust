use tf_ml::{datasets::load_iris, metrics::*, preprocessing::StandardScaler, *};
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn logistic_binary_solution_has_small_stationarity_residual() -> Result<()> {
    let x = vec![vec![-1.], vec![1.]];
    let model = LogisticRegression::fit(&x, &[11, 42], Default::default())?;
    let q = model.predict_proba(&x)?;
    // Objective = summed log loss + ||w||^2 / 2. At optimum w = 2/(1+exp(w)).
    let w = (q[1][1] / q[1][0]).ln();
    close(w, 2. / (1. + w.exp()), 1e-7);
    close(w, 0.6748316143423994, 1e-7);
    close(q[0][0], q[1][1], 1e-10);
    assert_eq!(model.classes(), [11, 42]);
    assert_eq!(model.predict(&x)?, [11, 42]);
    assert_eq!(model.predict_proba(&[vec![1e6]])?[0], [0., 1.]);
    Ok(())
}

#[test]
fn logistic_intercepts_recover_multiclass_priors() -> Result<()> {
    let x = vec![vec![0., 0.]; 6];
    let m = LogisticRegression::fit(&x, &[7, 2, 2, 9, 9, 9], Default::default())?;
    for (p, want) in m.predict_proba(&x)?[0].iter().zip([2. / 6., 1. / 6., 0.5]) {
        close(*p, want, 1e-7);
    }
    assert!(m.predict(&[vec![0.]]).is_err());
    assert!(LogisticRegression::fit(&x, &[1; 6], Default::default()).is_err());
    assert!(LogisticRegression::fit(
        &x,
        &[1, 2, 2, 3, 3, 3],
        LogisticOptions {
            max_iter: 1,
            ..Default::default()
        }
    )
    .is_err());
    Ok(())
}

#[test]
fn svm_margin_support_vectors_and_soft_box() -> Result<()> {
    let x = vec![vec![-3.], vec![-1.], vec![1.], vec![5.]];
    let model = SvmClassifier::fit(&x, &[3, 3, 8, 8], Default::default())?;
    assert_eq!(model.classes(), [3, 8]);
    assert_eq!(model.support_counts(), [2]);
    for (row, score) in x.iter().zip(model.decision_function(&x)?) {
        close(score[0], row[0], 1e-6);
    }
    let m = SvmClassifier::fit(
        &x[1..3],
        &[3, 8],
        SvmOptions {
            c: 0.1,
            ..Default::default()
        },
    )?;
    close(m.decision_function(&x)?[2][0], 0.2, 1e-8);
    Ok(())
}
#[test]
fn svm_rbf_solves_xor_and_degenerate_inputs_return_safely() -> Result<()> {
    let x = vec![vec![0., 0.], vec![0., 1.], vec![1., 0.], vec![1., 1.]];
    let y = [3, 9, 9, 3];
    let opts = SvmOptions {
        kernel: Kernel::Rbf { gamma: 2. },
        c: 10.,
        ..Default::default()
    };
    let m = SvmClassifier::fit(&x, &y, opts)?;
    assert_eq!(m.predict(&x)?, y);
    for (score, label) in m.decision_function(&x)?.iter().zip(y) {
        close(score[0], if label == 3 { -1. } else { 1. }, 1e-5);
    }
    let duplicates = vec![vec![0.]; 3];
    let m = SvmClassifier::fit(&duplicates, &[1, 1, 3], Default::default())?;
    assert_eq!(m.predict(&duplicates)?, [1; 3]);
    assert!(SvmClassifier::fit(
        &x,
        &y,
        SvmOptions {
            kernel: Kernel::Rbf { gamma: 0. },
            ..opts
        }
    )
    .is_err());
    assert!(SvmClassifier::fit(
        &x,
        &y,
        SvmOptions {
            max_iter: 1,
            ..opts
        }
    )
    .is_err());
    Ok(())
}

#[test]
fn pca_known_spectrum_and_projector() -> Result<()> {
    let x = vec![vec![5., 5.], vec![1., 1.], vec![4., 2.], vec![2., 4.]];
    let p = Pca::fit(&x, 1)?;
    assert_eq!(p.mean(), [3., 3.]);
    close(p.explained_variance()[0], 16. / 3., 1e-10);
    close(p.explained_variance_ratio()[0], 0.8, 1e-10);
    let projected = p.inverse_transform(&p.transform(&x)?)?;
    for (row, v) in projected.iter().zip([5., 1., 3., 3.]) {
        for a in row {
            close(*a, v, 1e-10);
        }
    }
    let p = Pca::fit(&x, 2)?;
    close(dot(&p.components()[0], &p.components()[1]), 0., 1e-12);
    close(p.explained_variance()[1], 4. / 3., 1e-10);
    assert!(p.transform(&[vec![1.]]).is_err());
    assert!(p.inverse_transform(&[vec![1.]]).is_err());
    Ok(())
}

#[test]
fn pca_wide_and_rank_deficient() -> Result<()> {
    let x = vec![
        vec![1., 2., 3., 4.],
        vec![2., 4., 6., 8.],
        vec![3., 6., 9., 12.],
    ];
    let p = Pca::fit(&x, 2)?;
    close(p.explained_variance_ratio()[0], 1., 1e-12);
    for (a, b) in x
        .concat()
        .iter()
        .zip(p.inverse_transform(&p.transform(&x)?)?.concat())
    {
        close(*a, b, 1e-10);
    }
    assert!(Pca::fit(&x, 0).is_err());
    assert!(Pca::fit(&x, 4).is_err());
    assert!(Pca::fit(&x[..1], 1).is_err());
    assert!(Pca::fit(&[vec![2.], vec![2.]], 1).is_err());
    Ok(())
}

#[test]
fn boosting_regression_matches_closed_form_residuals() -> Result<()> {
    let x = vec![vec![0.], vec![1.], vec![2.], vec![3.]];
    let y = [1., 1., 9., 9.];
    for rounds in [1, 2, 8] {
        let m = GradientBoostingRegressor::fit(
            &x,
            &y,
            BoostOptions {
                rounds,
                learning_rate: 0.25,
                max_depth: 1,
                ..Default::default()
            },
        )?;
        for (v, t) in m.predict(&x)?.iter().zip(y) {
            close(*v, t + (5. - t) * 0.75_f64.powi(rounds as i32), 1e-10);
        }
    }
    let m = GradientBoostingRegressor::fit(
        &x,
        &y,
        BoostOptions {
            min_samples_leaf: 3,
            ..Default::default()
        },
    )?;
    assert_eq!(m.predict(&x)?, [5.; 4]);
    Ok(())
}
#[test]
fn boosting_classification_improves_log_loss() -> Result<()> {
    let x = vec![vec![0.], vec![0.], vec![2.], vec![2.]];
    let y = [7, 7, 22, 22];
    let mut last = std::f64::consts::LN_2;
    for rounds in [1, 5, 30] {
        let m = GradientBoostingClassifier::fit(
            &x,
            &y,
            BoostOptions {
                rounds,
                ..Default::default()
            },
        )?;
        let probabilities = m.predict_proba(&x)?;
        let loss = -probabilities[0][0].ln();
        assert!(loss < last);
        last = loss;
        assert_eq!(m.classes(), [7, 22]);
        assert_eq!(m.predict(&x)?, y);
        if rounds == 1 {
            close(probabilities[0][0], 1. / (1. + (-0.1_f64).exp()), 1e-12);
        }
    }
    Ok(())
}

#[test]
fn all_estimators_reject_bad_parameters_and_data() {
    let x = vec![vec![1.], vec![2.]];
    let y = [0, 1];
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(SvmClassifier::fit(
            &x,
            &y,
            SvmOptions {
                c: bad,
                ..Default::default()
            }
        )
        .is_err());
        assert!(LogisticRegression::fit(
            &x,
            &y,
            LogisticOptions {
                l2: bad,
                ..Default::default()
            }
        )
        .is_err());
        assert!(GradientBoostingClassifier::fit(
            &x,
            &y,
            BoostOptions {
                learning_rate: bad,
                ..Default::default()
            }
        )
        .is_err());
    }
    for x in [
        vec![],
        vec![vec![0.], vec![]],
        vec![vec![1.], vec![f64::NAN]],
    ] {
        assert!(Pca::fit(&x, 1).is_err());
        assert!(LogisticRegression::fit(&x, &y, Default::default()).is_err());
        assert!(SvmClassifier::fit(&x, &y, Default::default()).is_err());
        assert!(GradientBoostingClassifier::fit(&x, &y, Default::default()).is_err());
        assert!(GradientBoostingRegressor::fit(&x, &[1., 2.], Default::default()).is_err());
    }
}

#[test]
fn iris_multiclass_holdout_over_multiple_seeds() -> Result<()> {
    let data = load_iris()?;
    let mut sums = [0.; 4];
    for seed in [7, 42, 100, 2026, 8192] {
        let (train, test) = data.stratified_split(0.2, seed)?;
        let scaler = StandardScaler::fit(train.features())?;
        let x = scaler.transform(train.features())?;
        let q = scaler.transform(test.features())?;
        let y = train.targets();
        let logistic = LogisticRegression::fit(&x, y, Default::default())?;
        let boost = GradientBoostingClassifier::fit(&x, y, Default::default())?;
        for probs in [logistic.predict_proba(&q)?, boost.predict_proba(&q)?] {
            for row in probs {
                assert!(row.iter().all(|p| *p >= 0.));
                close(row.iter().sum(), 1., 1e-12);
            }
        }
        let svm = SvmClassifier::fit(&x, y, Default::default())?;
        let rbf = SvmClassifier::fit(
            &x,
            y,
            SvmOptions {
                kernel: Kernel::Rbf { gamma: 0.25 },
                ..Default::default()
            },
        )?;
        let mut scores = vec![];
        for (sum, pred) in sums.iter_mut().zip([
            logistic.predict(&q)?,
            svm.predict(&q)?,
            rbf.predict(&q)?,
            boost.predict(&q)?,
        ]) {
            let score = accuracy_score(test.targets(), &pred)?;
            scores.push(score);
            *sum += score;
        }
        println!("seed={seed} logistic, linear SVM, RBF SVM, boosting {scores:?}");
    }
    for sum in sums {
        assert!(sum / 5. >= 0.85);
    }
    Ok(())
}

#[test]
fn svm_accepts_convergence_on_last_allowed_update() -> Result<()> {
    let x = [vec![-1.], vec![1.]];
    let m = SvmClassifier::fit(
        &x,
        &[0, 1],
        SvmOptions {
            max_iter: 1,
            ..Default::default()
        },
    )?;
    assert_eq!(m.decision_function(&x)?, x);
    Ok(())
}

#[test]
fn boosting_generalizes_to_unseen_points_on_a_quadratic() -> Result<()> {
    let sample = |start| {
        (start..=100)
            .step_by(2)
            .map(|i| {
                let v = i as f64 / 50. - 1.;
                (vec![v], v * v + 0.2 * v)
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let (x, y) = sample(0);
    let (q, t) = sample(1);
    let model = GradientBoostingRegressor::fit(&x, &y, Default::default())?;
    let pred = model.predict(&q)?;
    let r2 = r2_score(&t, &pred)?;
    println!(
        "quadratic holdout: R2={r2}, MAE={}",
        mean_absolute_error(&t, &pred)?
    );
    assert!(r2 > 0.97);
    Ok(())
}

#[test]
fn pca_scores_diagonalize_sample_covariance_on_iris() -> Result<()> {
    let data = load_iris()?;
    let x = data.features();
    let p = Pca::fit(x, 4)?;
    let z = p.transform(x)?;
    for i in 0..4 {
        close(
            z.iter().map(|r| r[i]).sum::<f64>() / x.len() as f64,
            0.,
            1e-12,
        );
        for j in 0..4 {
            let cov = z.iter().map(|r| r[i] * r[j]).sum::<f64>() / (x.len() - 1) as f64;
            close(
                cov,
                if i == j {
                    p.explained_variance()[i]
                } else {
                    0.
                },
                1e-10,
            );
        }
    }
    close(p.explained_variance_ratio().iter().sum(), 1., 1e-12);
    println!("Iris PCA ratios {:?}", p.explained_variance_ratio());
    Ok(())
}
