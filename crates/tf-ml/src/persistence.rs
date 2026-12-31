//! Versioned JSON snapshots for inference. No executable code or external paths.
use crate::{Result, Row, TfError};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{fs::File, io::Read, path::Path};

const MAX_BYTES: u64 = 128 * 1024 * 1024;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<T> {
    version: u32,
    kind: String,
    data: T,
}

fn failure(e: impl std::fmt::Display) -> TfError {
    TfError::SerializationError(e.to_string())
}

pub(crate) fn require(valid: bool) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(failure("inconsistent fitted model parameters"))
    }
}
pub(crate) fn labels_ok(v: &[usize], min: usize) -> bool {
    v.len() >= min && v.windows(2).all(|a| a[0] < a[1])
}
pub(crate) fn vector(v: &[f64], n: usize) -> bool {
    n > 0 && v.len() == n && v.iter().all(|x| x.is_finite())
}
pub(crate) fn matrix(v: &[Row], n: usize, p: usize) -> bool {
    n > 0 && v.len() == n && v.iter().all(|r| vector(r, p))
}

/// Load using the same fitted type used for saving. Files are limited to 128 MiB.
/// A model can contain training examples, notably for k-NN and SVM.
pub trait ModelFile: Serialize + DeserializeOwned {
    fn kind() -> String;
    /// Validate the stored dimensions and return the input feature count.
    fn input_width(&self) -> Result<usize>;

    fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.input_width()?;
        let file = Envelope {
            version: 1,
            kind: Self::kind(),
            data: self,
        };
        let bytes = serde_json::to_vec(&file).map_err(failure)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(failure("model exceeds 128 MiB"));
        }
        tf_core::checkpoint::replace_checkpoint(path.as_ref(), &bytes).map_err(failure)
    }

    fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(failure)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(failure)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(failure("model exceeds 128 MiB"));
        }
        let file: Envelope<Self> = serde_json::from_slice(&bytes).map_err(failure)?;
        if file.version != 1 || file.kind != Self::kind() {
            return Err(failure("unexpected model type or format version"));
        }
        file.data.input_width()?;
        Ok(file.data)
    }
}

// Serde remote derives provide field codecs. Interpose validation even when
// callers deserialize a fitted model directly, outside the file envelope.
macro_rules! checked_model {
    ($ty:ident,|$m:ident|$body:block) => {
        impl crate::ModelFile for $ty {
            fn kind() -> String {
                stringify!($ty).to_string()
            }
            fn input_width(&self) -> crate::Result<usize> {
                let $m = self;
                $body
            }
        }
        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(
                &self,
                s: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                Self::serialize(self, s)
            }
        }
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(
                d: D,
            ) -> std::result::Result<Self, D::Error> {
                let model = Self::deserialize(d)?;
                crate::ModelFile::input_width(&model).map_err(serde::de::Error::custom)?;
                Ok(model)
            }
        }
    };
}
pub(crate) use checked_model;
