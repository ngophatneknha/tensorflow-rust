//! Validated feature matrices paired with a single target per sample.
use crate::{invalid, paired, width, Result, Row};
use tf_core::Tensor;

#[derive(Debug, Clone, PartialEq)]
pub struct Dataset<Y> {
    x: Vec<Row>,
    y: Vec<Y>,
}

impl<Y> Dataset<Y> {
    pub fn new(x: Vec<Row>, y: Vec<Y>) -> Result<Self> {
        paired(&x, &y)?;
        width(&x)?;
        Ok(Self { x, y })
    }
    /// Explicitly accept NaN as missing. Fit an imputer within each training fold.
    pub fn with_missing(x: Vec<Row>, y: Vec<Y>) -> Result<Self> {
        paired(&x, &y)?;
        crate::features::missing_width(&x)?;
        Ok(Self { x, y })
    }
    pub fn len(&self) -> usize {
        self.y.len()
    }
    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }
    pub fn features(&self) -> &[Row] {
        &self.x
    }
    pub fn targets(&self) -> &[Y] {
        &self.y
    }
    pub fn n_features(&self) -> usize {
        self.x[0].len()
    }

    /// Reuse a 2-D tensor, including a transposed view, as a feature matrix.
    pub fn from_tensor(x: &Tensor, y: Vec<Y>) -> Result<Self> {
        let [_, p] = x.dims() else {
            return Err(invalid("features require a rank-2 tensor"));
        };
        if *p == 0 {
            return Err(invalid("empty feature dimension"));
        }
        Self::new(x.to_vec_f64()?.chunks(*p).map(<[f64]>::to_vec).collect(), y)
    }

    /// Convert features to the float32 format used by the neural network kernels.
    pub fn to_tensor(&self) -> Result<Tensor> {
        let data = self
            .x
            .iter()
            .flatten()
            .map(|&v| v as f32)
            .collect::<Vec<_>>();
        if !data.iter().all(|v| v.is_finite()) {
            return Err(invalid("features exceed float32 range"));
        }
        Tensor::from_vec(data, [self.len(), self.n_features()])
    }
}

impl<Y: Clone> Dataset<Y> {
    pub fn select(&self, indices: &[usize]) -> Result<Self> {
        if let Some(&i) = indices.iter().find(|&&i| i >= self.len()) {
            return Err(invalid(format!("sample index {i} is out of bounds")));
        }
        Self::with_missing(
            indices.iter().map(|&i| self.x[i].clone()).collect(),
            indices.iter().map(|&i| self.y[i].clone()).collect(),
        )
    }
}

/// Read simple, unquoted numeric rows. The last field contains the target.
/// Blank lines and lines starting with '#' are ignored. Parse errors include line numbers.
pub fn from_csv<Y>(
    text: &str,
    header: bool,
    parse_label: impl FnMut(&str) -> Option<Y>,
) -> Result<Dataset<Y>> {
    parse_csv(text, header, false, parse_label)
}

/// Treat empty feature fields as NaN. Reject textual NaNs and infinities.
pub fn from_csv_with_missing<Y>(
    text: &str,
    header: bool,
    parse_label: impl FnMut(&str) -> Option<Y>,
) -> Result<Dataset<Y>> {
    parse_csv(text, header, true, parse_label)
}
fn parse_csv<Y>(
    text: &str,
    header: bool,
    missing: bool,
    mut parse_label: impl FnMut(&str) -> Option<Y>,
) -> Result<Dataset<Y>> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut lines = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty() && !line.trim_start().starts_with('#'));
    let mut columns = if header {
        lines.next().map(|(_, line)| line.split(',').count())
    } else {
        None
    };
    for (i, line) in lines {
        let mut fields = line.split(',').map(str::trim).collect::<Vec<_>>();
        let line_no = i + 1;
        if fields.len() < 2 || *columns.get_or_insert(fields.len()) != fields.len() {
            return Err(invalid(format!("wrong column count on line {line_no}")));
        }
        let label = fields
            .pop()
            .and_then(&mut parse_label)
            .ok_or_else(|| invalid(format!("invalid target on line {line_no}")))?;
        let row = fields
            .iter()
            .enumerate()
            .map(|(j, v)| {
                if missing && v.is_empty() {
                    return Ok(f64::NAN);
                }
                v.parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| {
                        invalid(format!(
                            "invalid feature on line {line_no}, column {}",
                            j + 1
                        ))
                    })
            })
            .collect::<Result<Row>>()?;
        x.push(row);
        y.push(label);
    }
    Dataset::with_missing(x, y)
}

/// Species in label order for the bundled Iris dataset.
pub const IRIS_NAMES: [&str; 3] = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"];

/// Fisher (1936), Iris, UCI Machine Learning Repository, CC BY 4.0.
/// <https://doi.org/10.24432/C56C76>. Uses the bezdekIris.data variant.
pub fn load_iris() -> Result<Dataset<usize>> {
    from_csv(include_str!("../data/iris.csv"), false, |name| {
        IRIS_NAMES.iter().position(|&n| n == name)
    })
}
