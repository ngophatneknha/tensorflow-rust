//! Everything required for inference, including feature order and label meanings.
use super::{network, Options, Outcome};
use serde::{Deserialize, Serialize};
use tf_rs::{
    ml::{preprocessing::StandardScaler, *},
    Tensor, TfError,
};

#[derive(Serialize, Deserialize)]
enum Classifier {
    Forest(RandomForestClassifier),
    Ada(AdaBoostClassifier),
    Extra(ExtraTreesClassifier),
    Tree(DecisionTreeClassifier),
    Bayes(GaussianNB),
    Knn(KNeighborsClassifier),
    Logistic(LogisticRegression),
    Svm(SvmClassifier),
    Boost(GradientBoostingClassifier),
    // Fixed architecture: input -> Dense(16, ReLU) -> Dense(classes).
    Mlp([Vec<f32>; 4]),
}
#[derive(Serialize, Deserialize)]
enum Estimator {
    Classification {
        model: Classifier,
        names: Vec<String>,
    },
    Linear(LinearRegression),
    Boost(GradientBoostingRegressor),
    Projection,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Transform {
    columns: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    features: Option<FeaturePipeline>,
    scaler: Option<StandardScaler>,
    pca: Option<Pca>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bundle {
    transform: Transform,
    estimator: Estimator,
}
pub(super) enum Output {
    Labels(Vec<usize>),
    Values(Row),
    Components(Vec<Row>),
}

fn ensure(valid: bool) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(TfError::SerializationError(
            "invalid model, feature schema or label map".into(),
        ))
    }
}
fn distinct(v: &[String]) -> bool {
    v.iter().all(|s| !s.is_empty() && !s.contains(['\r', '\n']))
        && v.iter().collect::<std::collections::BTreeSet<_>>().len() == v.len()
}

impl ModelFile for Bundle {
    fn kind() -> String {
        "tf-tabular".into()
    }
    fn input_width(&self) -> Result<usize> {
        let p = match &self.estimator {
            Estimator::Classification { model, names } => {
                ensure(names.len() >= 2 && names.len() <= 4096 && distinct(names))?;
                let (p, classes) = match model {
                    Classifier::Ada(m) => (m.input_width()?, m.classes()),
                    Classifier::Extra(m) => (m.input_width()?, m.classes()),
                    Classifier::Forest(m) => (m.input_width()?, m.classes()),
                    Classifier::Tree(m) => (m.input_width()?, m.classes()),
                    Classifier::Bayes(m) => (m.input_width()?, m.classes()),
                    Classifier::Knn(m) => (m.input_width()?, m.classes()),
                    Classifier::Logistic(m) => (m.input_width()?, m.classes()),
                    Classifier::Svm(m) => (m.input_width()?, m.classes()),
                    Classifier::Boost(m) => (m.input_width()?, m.classes()),
                    Classifier::Mlp([w, b, v, c]) => {
                        ensure(
                            !w.is_empty()
                                && w.len() % 16 == 0
                                && b.len() == 16
                                && v.len() == 16 * names.len()
                                && c.len() == names.len()
                                && w.iter().chain(b).chain(v).chain(c).all(|v| v.is_finite()),
                        )?;
                        (w.len() / 16, &[][..])
                    }
                };
                ensure(
                    matches!(model, Classifier::Mlp(_))
                        || classes.iter().copied().eq(0..names.len()),
                )?;
                p
            }
            Estimator::Linear(m) => m.input_width()?,
            Estimator::Boost(m) => m.input_width()?,
            Estimator::Projection => self
                .transform
                .pca
                .as_ref()
                .ok_or_else(|| TfError::SerializationError("missing PCA".into()))?
                .components()
                .len(),
        };
        let width = if let Some(pca) = &self.transform.pca {
            ensure(pca.components().len() == p)?;
            pca.input_width()?
        } else {
            p
        };
        if let Some(s) = &self.transform.scaler {
            ensure(s.input_width()? == width)?;
        }
        let width = if let Some(f) = &self.transform.features {
            ensure(f.output_width()? == width)?;
            f.input_width()?
        } else {
            width
        };
        if let Some(names) = &self.transform.columns {
            ensure(names.len() == width && distinct(names))?;
        }
        Ok(width)
    }
}

impl Transform {
    fn fit(x: &[Row], opts: &Options, columns: Option<Vec<String>>) -> Result<(Self, Vec<Row>)> {
        let scale = matches!(
            opts.model.as_str(),
            "logistic" | "svm" | "svm-rbf" | "mlp" | "knn"
        ) || (opts.pca.is_some() && opts.model != "pca");
        let steps = opts.steps();
        let fitted = (!steps.is_empty())
            .then(|| FeaturePipeline::fit_transform(x, &steps))
            .transpose()?;
        let x = fitted.as_ref().map_or(x, |(_, rows)| rows.as_slice());
        let scaler = scale.then(|| StandardScaler::fit(x)).transpose()?;
        let mut rows = if let Some(s) = &scaler {
            s.transform(x)?
        } else {
            x.to_vec()
        };
        let pca = opts.pca.map(|k| Pca::fit(&rows, k)).transpose()?;
        if let Some(p) = &pca {
            rows = p.transform(&rows)?;
        }
        Ok((
            Self {
                columns,
                features: fitted.map(|(m, _)| m),
                scaler,
                pca,
            },
            rows,
        ))
    }
    fn apply(&self, x: &[Row]) -> Result<Vec<Row>> {
        let rows = self.features.as_ref().map(|f| f.transform(x)).transpose()?;
        let x = rows.as_deref().unwrap_or(x);
        let z = if let Some(s) = &self.scaler {
            s.transform(x)?
        } else {
            x.to_vec()
        };
        if let Some(p) = &self.pca {
            p.transform(&z)
        } else {
            Ok(z)
        }
    }
}

impl Bundle {
    pub(super) fn accepts_missing(&self) -> bool {
        self.transform
            .features
            .as_ref()
            .is_some_and(FeaturePipeline::accepts_missing)
    }
    pub(super) fn fit_classifier(
        data: &Dataset<usize>,
        names: Vec<String>,
        columns: Option<Vec<String>>,
        opts: &Options,
    ) -> Outcome<Self> {
        let (transform, rows) = Transform::fit(data.features(), opts, columns)?;
        let x = &rows;
        let y = data.targets();
        let model = match opts.model.as_str() {
            "forest" => Classifier::Forest(RandomForestClassifier::fit(
                x,
                y,
                ForestOptions {
                    seed: opts.seed,
                    ..Default::default()
                },
            )?),
            "tree" => Classifier::Tree(DecisionTreeClassifier::fit(x, y, Default::default())?),
            "bayes" => Classifier::Bayes(GaussianNB::fit(x, y)?),
            "knn" => Classifier::Knn(KNeighborsClassifier::fit(
                x,
                y,
                opts.parameter.unwrap_or(5.) as usize,
            )?),
            "mlp" => Classifier::Mlp(network(x, y, names.len(), opts.seed)?),
            "logistic" => Classifier::Logistic(LogisticRegression::fit(
                x,
                y,
                LogisticOptions {
                    l2: opts.parameter.unwrap_or(1.),
                    ..Default::default()
                },
            )?),
            "svm" | "svm-rbf" => {
                let kernel = if opts.model == "svm" {
                    Kernel::Linear
                } else {
                    Kernel::Rbf {
                        gamma: 1. / x[0].len() as f64,
                    }
                };
                Classifier::Svm(SvmClassifier::fit(
                    x,
                    y,
                    SvmOptions {
                        kernel,
                        c: opts.parameter.unwrap_or(1.),
                        ..Default::default()
                    },
                )?)
            }
            "ada" => Classifier::Ada(AdaBoostClassifier::fit(x, y, 100, 0.7)?),
            "extra" => Classifier::Extra(ExtraTreesClassifier::fit(
                x,
                y,
                ForestOptions {
                    seed: opts.seed,
                    ..Default::default()
                },
            )?),
            "hist" => Classifier::Boost(GradientBoostingClassifier::fit_histogram(
                x,
                y,
                Default::default(),
                32,
            )?),
            "boost" => {
                Classifier::Boost(GradientBoostingClassifier::fit(x, y, Default::default())?)
            }
            other => return Err(format!("unknown model {other}").into()),
        };
        Ok(Self {
            transform,
            estimator: Estimator::Classification { model, names },
        })
    }
    pub(super) fn fit_regressor(
        data: &Dataset<f64>,
        columns: Option<Vec<String>>,
        opts: &Options,
    ) -> Result<Self> {
        let (transform, x) = Transform::fit(data.features(), opts, columns)?;
        let y = data.targets();
        let estimator = match opts.model.as_str() {
            "hist-reg" => Estimator::Boost(GradientBoostingRegressor::fit_histogram(
                &x,
                y,
                Default::default(),
                32,
            )?),
            "boost-reg" => {
                Estimator::Boost(GradientBoostingRegressor::fit(&x, y, Default::default())?)
            }
            _ => Estimator::Linear(LinearRegression::ridge(
                &x,
                y,
                if opts.model == "ridge" {
                    opts.parameter.unwrap_or(1.)
                } else {
                    0.
                },
            )?),
        };
        Ok(Self {
            transform,
            estimator,
        })
    }
    pub(super) fn projection(
        x: &[Row],
        columns: Option<Vec<String>>,
        opts: &Options,
    ) -> Result<Self> {
        let (transform, _) = Transform::fit(x, opts, columns)?;
        Ok(Self {
            transform,
            estimator: Estimator::Projection,
        })
    }
    pub(super) fn columns(&self) -> Option<&[String]> {
        self.transform.columns.as_deref()
    }
    pub(super) fn names(&self) -> &[String] {
        if let Estimator::Classification { names, .. } = &self.estimator {
            names
        } else {
            &[]
        }
    }
    pub(super) fn predict(&self, rows: &[Row]) -> Result<Output> {
        let z = self.transform.apply(rows)?;
        let x = &z;
        match &self.estimator {
            Estimator::Projection => Ok(Output::Components(z)),
            Estimator::Linear(m) => Ok(Output::Values(m.predict(x)?)),
            Estimator::Boost(m) => Ok(Output::Values(m.predict(x)?)),
            Estimator::Classification { model, names } => Ok(Output::Labels(match model {
                Classifier::Ada(m) => m.predict(x)?,
                Classifier::Extra(m) => m.predict(x)?,
                Classifier::Forest(m) => m.predict(x)?,
                Classifier::Tree(m) => m.predict(x)?,
                Classifier::Bayes(m) => m.predict(x)?,
                Classifier::Knn(m) => m.predict(x)?,
                Classifier::Logistic(m) => m.predict(x)?,
                Classifier::Svm(m) => m.predict(x)?,
                Classifier::Boost(m) => m.predict(x)?,
                Classifier::Mlp([w, b, v, c]) => {
                    let data = Dataset::new(z, vec![(); rows.len()])?.to_tensor()?;
                    let hidden = data
                        .matmul(&Tensor::from_vec(w.clone(), [w.len() / 16, 16])?)?
                        .add(&Tensor::from_1d(b))?
                        .relu()?;
                    let scores = hidden
                        .matmul(&Tensor::from_vec(v.clone(), [16, names.len()])?)?
                        .add(&Tensor::from_1d(c))?;
                    ensure(scores.to_vec()?.iter().all(|s| s.is_finite()))?;
                    scores.argmax(-1)?.0
                }
            })),
        }
    }
}
