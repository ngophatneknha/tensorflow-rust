//! Compose trainable feature steps with a typed estimator.
use crate::{
    persistence::{checked_model, require},
    preprocessing::*,
    *,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub enum Step {
    Impute(ImputeStrategy),
    OneHot {
        columns: Vec<usize>,
        unknown: UnknownCategory,
    },
    Polynomial {
        degree: usize,
        include_bias: bool,
    },
    Standardize,
    MinMax,
    Pca(usize),
}

#[derive(Debug, Serialize, Deserialize)]
enum Fitted {
    Impute(SimpleImputer),
    OneHot(OneHotEncoder),
    Polynomial(PolynomialFeatures),
    Standardize(StandardScaler),
    MinMax(MinMaxScaler),
    Pca(Pca),
}
impl Fitted {
    fn fit(x: &[Row], step: &Step) -> Result<Self> {
        Ok(match step {
            Step::Impute(s) => Self::Impute(SimpleImputer::fit(x, *s)?),
            Step::OneHot { columns, unknown } => {
                Self::OneHot(OneHotEncoder::fit(x, columns, *unknown)?)
            }
            Step::Polynomial {
                degree,
                include_bias,
            } => Self::Polynomial(PolynomialFeatures::fit(x, *degree, *include_bias)?),
            Step::Standardize => Self::Standardize(StandardScaler::fit(x)?),
            Step::MinMax => Self::MinMax(MinMaxScaler::fit(x)?),
            Step::Pca(k) => Self::Pca(Pca::fit(x, *k)?),
        })
    }
    fn widths(&self) -> Result<(usize, usize)> {
        let p = match self {
            Self::Impute(m) => m.input_width()?,
            Self::Standardize(m) => m.input_width()?,
            Self::MinMax(m) => m.input_width()?,
            Self::OneHot(m) => return Ok((m.input_width()?, m.output_width())),
            Self::Polynomial(m) => return Ok((m.input_width()?, m.output_width()?)),
            Self::Pca(m) => return Ok((m.input_width()?, m.components().len())),
        };
        Ok((p, p))
    }
    fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        match self {
            Self::Impute(m) => m.transform(x),
            Self::OneHot(m) => m.transform(x),
            Self::Polynomial(m) => m.transform(x),
            Self::Standardize(m) => m.transform(x),
            Self::MinMax(m) => m.transform(x),
            Self::Pca(m) => m.transform(x),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct FeaturePipeline {
    p: usize,
    steps: Vec<Fitted>,
}
impl FeaturePipeline {
    /// Fit each step on the output of its predecessor. Returns the training matrix as well.
    pub fn fit_transform(x: &[Row], spec: &[Step]) -> Result<(Self, Vec<Row>)> {
        let p = features::missing_width(x)?;
        let mut steps = Vec::new();
        let mut rows = std::borrow::Cow::Borrowed(x);
        for step in spec {
            let fitted = Fitted::fit(&rows, step)?;
            rows = std::borrow::Cow::Owned(fitted.transform(&rows)?);
            steps.push(fitted);
        }
        width(&rows)?;
        Ok((Self { p, steps }, rows.into_owned()))
    }
    pub fn fit(x: &[Row], spec: &[Step]) -> Result<Self> {
        Ok(Self::fit_transform(x, spec)?.0)
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        let mut rows = std::borrow::Cow::Borrowed(x);
        if self.steps.is_empty() {
            check(x, self.p)?;
        }
        for step in &self.steps {
            rows = std::borrow::Cow::Owned(step.transform(&rows)?);
        }
        Ok(rows.into_owned())
    }
    pub fn output_width(&self) -> Result<usize> {
        let mut p = self.p;
        require(p > 0)?;
        for step in &self.steps {
            let (input, output) = step.widths()?;
            require(input == p)?;
            p = output;
        }
        Ok(p)
    }
    pub fn accepts_missing(&self) -> bool {
        matches!(self.steps.first(), Some(Fitted::Impute(_)))
    }
}
checked_model!(FeaturePipeline, |m| {
    m.output_width()?;
    Ok(m.p)
});

/// A fitted preprocessing sequence and its estimator, persisted together.
#[derive(Debug, Serialize)]
pub struct Pipeline<M> {
    features: FeaturePipeline,
    model: M,
}
impl<M: Predict> Pipeline<M> {
    pub fn fit(
        x: &[Row],
        y: &[M::Output],
        steps: &[Step],
        train: impl FnOnce(&[Row], &[M::Output]) -> Result<M>,
    ) -> Result<Self> {
        paired(x, y)?;
        let (features, rows) = FeaturePipeline::fit_transform(x, steps)?;
        let model = train(&rows, y)?;
        Ok(Self { features, model })
    }
    pub fn features(&self) -> &FeaturePipeline {
        &self.features
    }
    pub fn model(&self) -> &M {
        &self.model
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<M::Output>> {
        self.model.predict(&self.features.transform(x)?)
    }
}
impl<M: Predict> Predict for Pipeline<M> {
    type Output = M::Output;
    fn predict(&self, x: &[Row]) -> Result<Vec<Self::Output>> {
        self.predict(x)
    }
}
impl<M: ModelFile> ModelFile for Pipeline<M> {
    fn kind() -> String {
        format!("Pipeline<{}>", M::kind())
    }
    fn input_width(&self) -> Result<usize> {
        require(self.features.output_width()? == self.model.input_width()?)?;
        Ok(self.features.p)
    }
}
impl<'de, M: ModelFile> Deserialize<'de> for Pipeline<M> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields<T> {
            features: FeaturePipeline,
            model: T,
        }
        let Fields { features, model } = Fields::<M>::deserialize(d)?;
        let value = Self { features, model };
        value.input_width().map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}
