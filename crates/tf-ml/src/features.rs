//! Tabular feature transforms. The fitted state never depends on query rows.
use crate::{
    check, finite, invalid,
    persistence::{checked_model, require, vector},
    width, Result, Row,
};

pub(crate) fn missing_width(x: &[Row]) -> Result<usize> {
    let p = x.first().map_or(0, Vec::len);
    if p == 0
        || x.iter()
            .any(|r| r.len() != p || r.iter().any(|v| v.is_infinite()))
    {
        return Err(invalid(
            "expected rectangular nonempty features without infinities",
        ));
    }
    Ok(p)
}

#[derive(Debug, Clone, Copy)]
pub enum ImputeStrategy {
    Mean,
    Median,
    MostFrequent,
    Constant(f64),
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct SimpleImputer {
    fill: Row,
}
impl SimpleImputer {
    /// Ignore NaNs. Ties for most frequent use the smallest value.
    pub fn fit(x: &[Row], strategy: ImputeStrategy) -> Result<Self> {
        let p = missing_width(x)?;
        if let ImputeStrategy::Constant(c) = strategy {
            return Ok(Self {
                fill: vec![finite(c)?; p],
            });
        }
        let mut fill = Vec::with_capacity(p);
        for j in 0..p {
            let mut vals: Row = x.iter().map(|r| r[j]).filter(|v| !v.is_nan()).collect();
            if vals.is_empty() {
                return Err(invalid(format!("no observed values in column {j}")));
            }
            let n = vals.len();
            let value = if matches!(strategy, ImputeStrategy::Mean) {
                // Scale first to avoid overflow when a column is near f64::MAX.
                let scale = vals.iter().map(|v| v.abs()).fold(0., f64::max);
                if scale == 0. {
                    0.
                } else {
                    (vals.iter().map(|v| v / scale).sum::<f64>() / n as f64) * scale
                }
            } else {
                vals.sort_unstable_by(f64::total_cmp);
                if matches!(strategy, ImputeStrategy::Median) {
                    vals[n / 2].midpoint(vals[(n - 1) / 2])
                } else {
                    let mut best = (0, 0.);
                    for run in vals.chunk_by(|a, b| a == b) {
                        if run.len() > best.0 {
                            best = (run.len(), run[0]);
                        }
                    }
                    best.1
                }
            };
            fill.push(finite(value)?);
        }
        Ok(Self { fill })
    }
    pub fn statistics(&self) -> &[f64] {
        &self.fill
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        if !x.is_empty() && missing_width(x)? != self.fill.len() {
            return Err(invalid("imputer width mismatch"));
        }
        Ok(x.iter()
            .map(|r| {
                r.iter()
                    .zip(&self.fill)
                    .map(|(&v, &s)| if v.is_nan() { s } else { v })
                    .collect()
            })
            .collect())
    }
}
checked_model!(SimpleImputer, |m| {
    require(vector(&m.fill, m.fill.len()))?;
    Ok(m.fill.len())
});

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum UnknownCategory {
    Error,
    Ignore,
}

/// Numeric category IDs. Selected columns expand in place, with ascending levels.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct OneHotEncoder {
    levels: Vec<Option<Row>>,
    unknown: UnknownCategory,
}
impl OneHotEncoder {
    pub fn fit(x: &[Row], columns: &[usize], unknown: UnknownCategory) -> Result<Self> {
        let mut levels = vec![None; width(x)?];
        if columns.is_empty() {
            return Err(invalid("select at least one categorical column"));
        }
        for &j in columns {
            if j >= levels.len() || levels[j].is_some() {
                return Err(invalid("invalid or duplicate categorical column"));
            }
            let mut values: Row = x.iter().map(|r| r[j]).collect();
            values.sort_unstable_by(f64::total_cmp);
            values.dedup();
            levels[j] = Some(values);
        }
        Ok(Self { levels, unknown })
    }
    pub fn categories(&self) -> &[Option<Row>] {
        &self.levels
    }
    pub fn output_width(&self) -> usize {
        self.levels
            .iter()
            .map(|c| c.as_ref().map_or(1, Vec::len))
            .sum()
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.levels.len())?;
        let size = self.output_width();
        check_dense(x.len(), size)?;
        x.iter()
            .map(|r| {
                let mut out = vec![0.; size];
                let mut offset = 0;
                for (j, level) in self.levels.iter().enumerate() {
                    if let Some(values) = level {
                        match values
                            .binary_search_by(|v| v.partial_cmp(&r[j]).expect("finite values"))
                        {
                            Ok(i) => out[offset + i] = 1.,
                            Err(_) if matches!(self.unknown, UnknownCategory::Error) => {
                                return Err(invalid(format!("unknown category in column {j}")))
                            }
                            _ => (),
                        }
                        offset += values.len();
                    } else {
                        out[offset] = r[j];
                        offset += 1;
                    }
                }
                Ok(out)
            })
            .collect()
    }
}
checked_model!(OneHotEncoder, |m| {
    require(
        m.levels.iter().any(Option::is_some)
            && m.levels
                .iter()
                .flatten()
                .all(|v| vector(v, v.len()) && v.windows(2).all(|w| w[0] < w[1])),
    )?;
    Ok(m.levels.len())
});

// Limit a single dense expansion to 512 MiB of values.
fn check_dense(n: usize, p: usize) -> Result<()> {
    if n.saturating_mul(p) > 64 * 1024 * 1024 {
        return Err(invalid(
            "dense expansion too large, transform smaller batches",
        ));
    }
    Ok(())
}

/// Monomials of degrees 1..=degree in graded lexicographic order.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct PolynomialFeatures {
    p: usize,
    degree: usize,
    include_bias: bool,
}
impl PolynomialFeatures {
    pub fn fit(x: &[Row], degree: usize, include_bias: bool) -> Result<Self> {
        let model = Self {
            p: width(x)?,
            degree,
            include_bias,
        };
        model.output_width()?;
        Ok(model)
    }
    pub fn output_width(&self) -> Result<usize> {
        if self.p == 0 || self.p > 1_000_000 || !(1..=32).contains(&self.degree) {
            return Err(invalid(
                "expected 1..=32 polynomial degree and 1..=1000000 columns",
            ));
        }
        // C(p+d, d) counts the constant too. Bound intermediate work before allocating.
        let mut n = 1_u64;
        for d in 1..=self.degree as u64 {
            n = n * (self.p as u64 + d) / d;
            if n > 1_000_001 {
                return Err(invalid("too many polynomial terms"));
            }
        }
        Ok(n as usize - usize::from(!self.include_bias))
    }
    pub fn transform(&self, x: &[Row]) -> Result<Vec<Row>> {
        check(x, self.p)?;
        let size = self.output_width()?;
        check_dense(x.len(), size)?;
        x.iter()
            .map(|r| {
                let mut out = Vec::with_capacity(size);
                if self.include_bias {
                    out.push(1.);
                }
                for d in 1..=self.degree {
                    products(r, d, 1., &mut out)?;
                }
                Ok(out)
            })
            .collect()
    }
}
fn products(r: &[f64], degree: usize, prefix: f64, out: &mut Row) -> Result<()> {
    for (j, v) in r.iter().enumerate() {
        let value = finite(v * prefix)?;
        if degree == 1 {
            out.push(value);
        } else {
            products(&r[j..], degree - 1, value, out)?;
        }
    }
    Ok(())
}
checked_model!(PolynomialFeatures, |m| {
    m.output_width()?;
    Ok(m.p)
});
