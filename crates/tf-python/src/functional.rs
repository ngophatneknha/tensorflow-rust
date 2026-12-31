use super::*;

#[pyclass]
pub(super) struct PySharedLayer {
    pub(super) layer: Arc<dyn Layer>,
}

#[pyclass(name = "SymbolicNode")]
#[derive(Clone)]
pub(super) struct PySymbolic {
    inner: SymbolicNode,
}

fn nodes(values: Vec<PySymbolic>) -> Vec<SymbolicNode> {
    values.into_iter().map(|v| v.inner).collect()
}

#[pymethods]
impl PySymbolic {
    #[new]
    fn new(shape: Vec<usize>) -> Self {
        Self {
            inner: SymbolicNode::input(shape),
        }
    }

    fn apply(&self, layer: &PySharedLayer) -> Self {
        Self {
            inner: self.inner.apply_shared(layer.layer.clone()),
        }
    }

    fn __add__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.add(&other.inner),
        }
    }

    #[staticmethod]
    fn concat(values: Vec<Self>, axis: isize) -> PyResult<Self> {
        Ok(Self {
            inner: SymbolicNode::concat(&nodes(values), axis).map_err(to_py_err)?,
        })
    }
}

fn tracked(values: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<TrackedTensor>> {
    values.iter().map(coerce_tracked).collect()
}

fn tensors(values: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<Tensor>> {
    Ok(tracked(values)?
        .into_iter()
        .map(TrackedTensor::into_tensor)
        .collect())
}

#[pyfunction]
pub(super) fn concat(values: Vec<Bound<'_, PyAny>>, axis: isize) -> PyResult<PyTensor> {
    let xs = tracked(values)?;
    let refs: Vec<_> = xs.iter().collect();
    Ok(PyTensor {
        inner: TrackedTensor::concat(&refs, axis).map_err(to_py_err)?,
    })
}

#[pyclass(name = "FunctionalModel")]
pub(super) struct PyFunctional {
    inner: FunctionalModel,
}

#[pymethods]
impl PyFunctional {
    #[new]
    fn new(inputs: Vec<PySymbolic>, outputs: Vec<PySymbolic>) -> PyResult<Self> {
        let inner = FunctionalModel::new(&nodes(inputs), &nodes(outputs)).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    fn count_params(&self) -> usize {
        self.inner.count_params()
    }

    fn trainable_variables(&self) -> Vec<PyVariable> {
        self.inner
            .trainable_variables()
            .into_iter()
            .map(|inner| PyVariable { inner })
            .collect()
    }

    fn __call__(&self, x: Vec<Bound<'_, PyAny>>, training: bool) -> PyResult<Vec<PyTensor>> {
        let out = self
            .inner
            .forward(&tracked(x)?, training)
            .map_err(to_py_err)?;
        Ok(out.into_iter().map(|inner| PyTensor { inner }).collect())
    }

    fn predict(&self, py: Python<'_>, x: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<PyTensor>> {
        let inputs = tensors(x)?;
        let outputs = py
            .allow_threads(|| self.inner.predict(&inputs))
            .map_err(to_py_err)?;
        Ok(outputs
            .into_iter()
            .map(|t| PyTensor { inner: t.into() })
            .collect())
    }

    #[pyo3(signature = (x, y, loss, optimizer, learning_rate, epochs, batch_size, shuffle, verbose, prefetch=0, log_dir=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        x: Vec<Bound<'_, PyAny>>,
        y: Vec<Bound<'_, PyAny>>,
        loss: &str,
        optimizer: &str,
        learning_rate: f32,
        epochs: usize,
        batch_size: usize,
        shuffle: bool,
        verbose: bool,
        prefetch: usize,
        log_dir: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let inputs = tensors(x)?;
        let targets = tensors(y)?;
        let (loss, mut optimizer) = training_components(loss, optimizer, learning_rate)?;
        let options = FitOptions {
            epochs,
            batch_size,
            shuffle,
            verbose,
            prefetch,
            log_dir: log_dir.map(std::path::Path::new),
        };
        let history = py
            .allow_threads(|| {
                self.inner.fit(
                    &inputs,
                    &targets,
                    loss.as_ref(),
                    optimizer.as_mut(),
                    options,
                )
            })
            .map_err(to_py_err)?;
        Ok(history.losses)
    }

    fn save_weights(&self, path: &str) -> PyResult<()> {
        self.inner.save_weights(path).map_err(to_py_err)
    }

    fn load_weights(&self, path: &str) -> PyResult<()> {
        self.inner.load_weights(path).map_err(to_py_err)
    }
}
