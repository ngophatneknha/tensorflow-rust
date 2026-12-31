use std::{fs, path::PathBuf};
use tf_ml::{preprocessing::*, *};
fn file(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("tf-ml-{}-{tag}.json", std::process::id()))
}

#[test]
fn round_trip_all_estimators_and_transforms() -> Result<()> {
    let d = datasets::load_iris()?;
    let x = d.features();
    let y = d.targets();
    let path = file("roundtrip");
    macro_rules! roundtrip {
        ($ty:ty,$value:expr,$method:ident) => {{
            let m = $value?;
            let expected = m.$method(x)?;
            m.save(&path)?;
            let restored = <$ty>::load(&path)?;
            assert_eq!(restored.$method(x)?, expected);
        }};
    }
    roundtrip!(
        LogisticRegression,
        LogisticRegression::fit(x, y, Default::default()),
        predict_proba
    );
    roundtrip!(
        SvmClassifier,
        SvmClassifier::fit(
            x,
            y,
            SvmOptions {
                kernel: Kernel::Rbf { gamma: 0.3 },
                ..Default::default()
            }
        ),
        decision_function
    );
    roundtrip!(Pca, Pca::fit(x, 3), transform);
    roundtrip!(
        GradientBoostingClassifier,
        GradientBoostingClassifier::fit(x, y, Default::default()),
        predict_proba
    );
    let targets = y.iter().map(|&v| v as f64).collect::<Vec<_>>();
    roundtrip!(
        GradientBoostingRegressor,
        GradientBoostingRegressor::fit(x, &targets, Default::default()),
        predict
    );
    roundtrip!(
        LinearRegression,
        LinearRegression::ridge(x, &targets, 1.),
        predict
    );
    roundtrip!(KMeans, KMeans::fit(x, 3, 2), predict);
    roundtrip!(
        KNeighborsClassifier,
        KNeighborsClassifier::fit(x, y, 4),
        predict_proba
    );
    roundtrip!(GaussianNB, GaussianNB::fit(x, y), predict_proba);
    roundtrip!(
        DecisionTreeClassifier,
        DecisionTreeClassifier::fit(x, y, Default::default()),
        predict_proba
    );
    roundtrip!(
        RandomForestClassifier,
        RandomForestClassifier::fit(x, y, Default::default()),
        predict_proba
    );
    roundtrip!(StandardScaler, StandardScaler::fit(x), transform);
    roundtrip!(MinMaxScaler, MinMaxScaler::fit(x), transform);
    roundtrip!(
        Standardized<LogisticRegression>,
        Standardized::fit(x, y, |x, y| LogisticRegression::fit(
            x,
            y,
            Default::default()
        )),
        predict
    );
    fs::remove_file(path).unwrap();
    Ok(())
}

#[test]
fn reject_unknown_version_wrong_kind_and_malformed_dimensions() -> Result<()> {
    let path = file("invalid");
    let model = LogisticRegression::fit(&[vec![0.], vec![1.]], &[9, 10], Default::default())?;
    model.save(&path)?;
    assert!(SvmClassifier::load(&path).is_err());
    let base: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for (key, v) in [
        ("/version", "2"),
        ("/data/weights", "[]"),
        ("/data/weights/0", "[1]"),
        ("/data/labels", "[1,1]"),
        ("/data/weights/0/0", "null"),
    ] {
        let mut doc = base.clone();
        *doc.pointer_mut(key).unwrap() = serde_json::from_str(v).unwrap();
        fs::write(&path, doc.to_string()).unwrap();
        assert!(LogisticRegression::load(&path).is_err(), "{key}");
    }
    fs::write(&path, "{").unwrap();
    assert!(LogisticRegression::load(&path).is_err());
    fs::remove_file(&path).unwrap();
    assert!(LogisticRegression::load(&path).is_err());
    assert!(model.save(path.join("unknown")).is_err());
    Ok(())
}

#[test]
fn corrupt_fitted_parameters_are_rejected_even_outside_the_envelope() -> Result<()> {
    let x = [vec![0., 0.], vec![1., 1.], vec![1., 2.]];
    let mut pca = serde_json::to_value(Pca::fit(&x, 2)?).unwrap();
    pca["components"][0] = serde_json::json!([0., 0.]);
    assert!(serde_json::from_value::<Pca>(pca).is_err());
    let mut svm =
        serde_json::to_value(SvmClassifier::fit(&x, &[0, 1, 1], Default::default())?).unwrap();
    svm["pairs"][0]["signed"] = serde_json::json!([]);
    assert!(serde_json::from_value::<SvmClassifier>(svm).is_err());
    let mut boost = serde_json::to_value(GradientBoostingClassifier::fit(
        &x,
        &[0, 1, 1],
        Default::default(),
    )?)
    .unwrap();
    boost["stages"][0] = serde_json::json!([]);
    assert!(serde_json::from_value::<GradientBoostingClassifier>(boost).is_err());
    Ok(())
}
