//! Column transforms fitted only on the training set.
use crate::{check, finite, width, Result, Row};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Affine {
    offset: Row,
    scale: Row,
}

impl Affine {
    fn apply(&self, x: &[Row], inverse: bool) -> Result<Vec<Row>> {
        check(x, self.scale.len())?;
        x.iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        finite(if inverse {
                            v * self.scale[i] + self.offset[i]
                        } else {
                            (v - self.offset[i]) / self.scale[i]
                        })
                    })
                    .collect()
            })
            .collect()
    }
}

/// Standardize using population variance. Constant columns use scale one.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct StandardScaler(Affine);
impl StandardScaler {
    pub fn fit(x: &[Row]) -> Result<Self> {
        let p = width(x)?;
        let mut offset = vec![0.; p];
        let mut scale = vec![0.; p];
        for (i, row) in x.iter().enumerate() {
            for j in 0..p {
                let delta = row[j] - offset[j];
                offset[j] = finite(offset[j] + delta / (i + 1) as f64)?;
                scale[j] = finite(scale[j] + delta * (row[j] - offset[j]))?;
            }
        }
        for s in &mut scale {
            *s = (*s / x.len() as f64).max(0.).sqrt();
            if *s == 0. {
                *s = 1.;
            }
        }
        Ok(Self(Affine { offset, scale }))
    }
    pub fn mean(&self) -> &[f64] {
        &self.0.offset
    }
    pub fn scale(&self) -> &[f64] {
        &self.0.scale
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        self.0.apply(x, false)
    }
    pub fn inverse_transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        self.0.apply(x, true)
    }
}

/// Map training minima to zero and nonconstant maxima to one. No clipping.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct MinMaxScaler(Affine);
impl MinMaxScaler {
    pub fn fit(x: &[Row]) -> Result<Self> {
        let p = width(x)?;
        let mut offset = x[0].clone();
        let mut scale = offset.clone();
        for row in x {
            for j in 0..p {
                offset[j] = offset[j].min(row[j]);
                scale[j] = scale[j].max(row[j]);
            }
        }
        for (s, m) in scale.iter_mut().zip(&offset) {
            *s = finite(*s - m)?;
            if *s == 0. {
                *s = 1.;
            }
        }
        Ok(Self(Affine { offset, scale }))
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        self.0.apply(x, false)
    }
    pub fn inverse_transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        self.0.apply(x, true)
    }
}

/// Fit standardization once and apply the same transform at inference.
#[derive(Debug, serde::Serialize)]
pub struct Standardized<M> {
    scaler: StandardScaler,
    model: M,
}

impl<M: crate::Predict> Standardized<M> {
    pub fn fit<Y>(
        x: &[Row],
        y: &[Y],
        train: impl FnOnce(&[Row], &[Y]) -> Result<M>,
    ) -> Result<Self> {
        crate::paired(x, y)?;
        let scaler = StandardScaler::fit(x)?;
        let model = train(&scaler.transform(x)?, y)?;
        Ok(Self { scaler, model })
    }
    pub fn predict(&self, x: &[Row]) -> Result<Vec<M::Output>> {
        self.model.predict(&self.scaler.transform(x)?)
    }
    pub fn scaler(&self) -> &StandardScaler {
        &self.scaler
    }
    pub fn model(&self) -> &M {
        &self.model
    }
}
use crate::persistence::{checked_model, require, vector, ModelFile};
impl Affine {
    fn validate(&self) -> Result<usize> {
        let p = self.offset.len();
        require(
            vector(&self.offset, p) && vector(&self.scale, p) && self.scale.iter().all(|&v| v > 0.),
        )?;
        Ok(p)
    }
}
checked_model!(StandardScaler, |m| { m.0.validate() });
checked_model!(MinMaxScaler, |m| { m.0.validate() });

impl<M: ModelFile> ModelFile for Standardized<M> {
    fn kind() -> String {
        format!("Standardized<{}>", M::kind())
    }
    fn input_width(&self) -> Result<usize> {
        let p = self.scaler.input_width()?;
        require(p == self.model.input_width()?)?;
        Ok(p)
    }
}
impl<'de, M: ModelFile> serde::Deserialize<'de> for Standardized<M> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields<T> {
            scaler: StandardScaler,
            model: T,
        }
        let Fields { scaler, model } = Fields::<M>::deserialize(d)?;
        let value = Self { scaler, model };
        value.input_width().map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}
