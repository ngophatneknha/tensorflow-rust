use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyList};
use std::sync::{Arc, Mutex};
use tf_autograd::{GradientTape, TensorId, TrackedTensor, Variable};
use tf_core::{Padding, Tensor, TfError};
use tf_nn::{
    Activation, Adam, BinaryCrossentropy, CategoricalCrossentropy, Conv2D, Dense, Dropout, Flatten,
    LayerNorm, Loss, MaxPool2D, MeanSquaredError, Optimizer, RMSprop, Sequential,
    SparseCategoricalCrossentropy, SGD,
};

fn to_py_err(e: TfError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_padding(padding: &str) -> PyResult<Padding> {
    match padding.to_uppercase().as_str() {
        "VALID" => Ok(Padding::Valid),
        "SAME" => Ok(Padding::Same),
        other => Err(PyValueError::new_err(format!(
            "Invalid padding '{other}', expected 'VALID' or 'SAME'"
        ))),
    }
}

fn parse_activation(name: Option<&str>) -> PyResult<Activation> {
    match name {
        None => Ok(Activation::Linear),
        Some(s) => Activation::from_name(s)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown activation '{s}'"))),
    }
}

/// Recursively extract nested Python numbers/lists into flat `Vec<f32>` and `shape`.
fn extract_nested(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, Vec<usize>)> {
    if let Ok(val) = obj.extract::<f32>() {
        return Ok((vec![val], vec![]));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let len = list.len();
        if len == 0 {
            return Ok((vec![], vec![0]));
        }
        let mut flat = Vec::new();
        let mut inner_shape: Option<Vec<usize>> = None;
        for item in list.iter() {
            let (sub_flat, sub_shape) = extract_nested(&item)?;
            match &inner_shape {
                None => inner_shape = Some(sub_shape),
                Some(expected) if expected != &sub_shape => {
                    return Err(PyValueError::new_err(format!(
                        "Ragged nested list: expected sub-shape {:?}, got {:?}",
                        expected, sub_shape
                    )));
                }
                _ => {}
            }
            flat.extend(sub_flat);
        }
        let mut shape = vec![len];
        if let Some(sub) = inner_shape {
            shape.extend(sub);
        }
        return Ok((flat, shape));
    }
    // Support tuples or numpy-like objects with `.tolist()`
    if obj.hasattr("tolist")? {
        let as_list = obj.call_method0("tolist")?;
        return extract_nested(&as_list);
    }
    if let Ok(seq) = obj.extract::<Vec<f32>>() {
        let n = seq.len();
        return Ok((seq, vec![n]));
    }
    Err(PyValueError::new_err(
        "Expected a float, nested Python list, or array with .tolist()",
    ))
}

/// Convert flat `Vec<f32>` + `shape` into nested Python lists (or scalar float).
fn to_nested_py(py: Python<'_>, data: &[f32], shape: &[usize]) -> PyResult<PyObject> {
    if shape.is_empty() {
        return Ok(data[0].into_pyobject(py)?.into_any().unbind());
    }
    if shape.len() == 1 {
        let list = PyList::new(py, data)?;
        return Ok(list.into_any().unbind());
    }
    let dim = shape[0];
    let stride: usize = shape[1..].iter().product();
    let mut items = Vec::with_capacity(dim);
    for i in 0..dim {
        let sub = to_nested_py(py, &data[i * stride..(i + 1) * stride], &shape[1..])?;
        items.push(sub);
    }
    let list = PyList::new(py, items)?;
    Ok(list.into_any().unbind())
}

fn coerce_tracked(obj: &Bound<'_, PyAny>) -> PyResult<TrackedTensor> {
    if let Ok(t) = obj.extract::<PyRef<'_, PyTensor>>() {
        return Ok(t.inner.clone());
    }
    if let Ok(v) = obj.extract::<PyRef<'_, PyVariable>>() {
        return Ok(v.inner.read());
    }
    let (data, shape) = extract_nested(obj)?;
    let tensor = Tensor::from_vec(data, shape).map_err(to_py_err)?;
    Ok(TrackedTensor::constant(tensor))
}

/// Python Tensor (`tf.Tensor`), automatically tracked by `tf.GradientTape`.
#[pyclass(name = "Tensor")]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: TrackedTensor,
}

#[pymethods]
impl PyTensor {
    #[new]
    fn new(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: coerce_tracked(data)?,
        })
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.tensor().dtype().name()
    }

    fn to_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let vals = self.inner.to_vec().map_err(to_py_err)?;
        to_nested_py(py, &vals, self.inner.dims())
    }

    fn item(&self) -> PyResult<f32> {
        self.inner.to_scalar().map_err(to_py_err)
    }

    fn reshape(&self, shape: Vec<isize>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.reshape(&shape).map_err(to_py_err)?,
        })
    }

    fn transpose(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.transpose().map_err(to_py_err)?,
        })
    }

    fn matmul(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        Ok(Self {
            inner: self.inner.matmul(&rhs).map_err(to_py_err)?,
        })
    }

    fn relu(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.relu().map_err(to_py_err)?,
        })
    }

    fn sigmoid(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.sigmoid().map_err(to_py_err)?,
        })
    }

    fn tanh(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.tanh().map_err(to_py_err)?,
        })
    }

    fn gelu(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.gelu().map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (axis = -1))]
    fn softmax(&self, axis: isize) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.softmax(axis).map_err(to_py_err)?,
        })
    }

    fn exp(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.exp().map_err(to_py_err)?,
        })
    }

    fn log(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.log().map_err(to_py_err)?,
        })
    }

    fn sqrt(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.sqrt().map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (axis = None, keepdims = false))]
    fn sum(&self, axis: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let out = match axis {
            None => self.inner.sum().map_err(to_py_err)?,
            Some(ax) => self.inner.sum_axes(&[ax], keepdims).map_err(to_py_err)?,
        };
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (axis = None, keepdims = false))]
    fn mean(&self, axis: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let out = match axis {
            None => self.inner.mean().map_err(to_py_err)?,
            Some(ax) => self.inner.mean_axes(&[ax], keepdims).map_err(to_py_err)?,
        };
        Ok(Self { inner: out })
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        Ok(Self {
            inner: self.inner.add(&rhs).map_err(to_py_err)?,
        })
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs = coerce_tracked(other)?;
        Ok(Self {
            inner: lhs.add(&self.inner).map_err(to_py_err)?,
        })
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        Ok(Self {
            inner: self.inner.sub(&rhs).map_err(to_py_err)?,
        })
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs = coerce_tracked(other)?;
        Ok(Self {
            inner: lhs.sub(&self.inner).map_err(to_py_err)?,
        })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        Ok(Self {
            inner: self.inner.mul(&rhs).map_err(to_py_err)?,
        })
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs = coerce_tracked(other)?;
        Ok(Self {
            inner: lhs.mul(&self.inner).map_err(to_py_err)?,
        })
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        Ok(Self {
            inner: self.inner.div(&rhs).map_err(to_py_err)?,
        })
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs = coerce_tracked(other)?;
        Ok(Self {
            inner: lhs.div(&self.inner).map_err(to_py_err)?,
        })
    }

    fn __matmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.matmul(other)
    }

    fn __neg__(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.neg().map_err(to_py_err)?,
        })
    }

    fn __pow__(&self, exp: f32, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.pow_scalar(exp).map_err(to_py_err)?,
        })
    }

    fn __repr__(&self) -> String {
        format!("{}", self.inner)
    }
}

/// Mutable trainable parameter (`tf.Variable`).
#[pyclass(name = "Variable")]
#[derive(Clone)]
pub struct PyVariable {
    pub(crate) inner: Variable,
}

#[pymethods]
impl PyVariable {
    #[new]
    #[pyo3(signature = (initial_value, trainable = true, name = None))]
    fn new(
        initial_value: &Bound<'_, PyAny>,
        trainable: bool,
        name: Option<String>,
    ) -> PyResult<Self> {
        let t = coerce_tracked(initial_value)?.into_tensor();
        let var = match name {
            Some(n) => Variable::named(t, n, trainable),
            None => {
                let v = Variable::new(t);
                if trainable {
                    v
                } else {
                    Variable::named(v.value(), v.name().to_string(), false)
                }
            }
        };
        Ok(Self { inner: var })
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().dims().to_vec()
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_string()
    }

    #[getter]
    fn trainable(&self) -> bool {
        self.inner.is_trainable()
    }

    fn read_value(&self) -> PyTensor {
        PyTensor {
            inner: self.inner.read(),
        }
    }

    fn to_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let t = self.inner.value();
        let vals = t.to_vec().map_err(to_py_err)?;
        to_nested_py(py, &vals, t.dims())
    }

    fn item(&self) -> PyResult<f32> {
        self.inner.value().to_scalar().map_err(to_py_err)
    }

    fn assign(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let t = coerce_tracked(value)?.into_tensor();
        self.inner.assign(t);
        Ok(())
    }

    fn assign_sub(&self, delta: &Bound<'_, PyAny>) -> PyResult<()> {
        let t = coerce_tracked(delta)?.into_tensor();
        self.inner.assign_sub(&t).map_err(to_py_err)
    }

    fn assign_add(&self, delta: &Bound<'_, PyAny>) -> PyResult<()> {
        let t = coerce_tracked(delta)?.into_tensor();
        self.inner.assign_add(&t).map_err(to_py_err)
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = self.inner.read();
        let rhs = coerce_tracked(other)?;
        Ok(PyTensor {
            inner: lhs.add(&rhs).map_err(to_py_err)?,
        })
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = coerce_tracked(other)?;
        let rhs = self.inner.read();
        Ok(PyTensor {
            inner: lhs.add(&rhs).map_err(to_py_err)?,
        })
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = self.inner.read();
        let rhs = coerce_tracked(other)?;
        Ok(PyTensor {
            inner: lhs.sub(&rhs).map_err(to_py_err)?,
        })
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = coerce_tracked(other)?;
        let rhs = self.inner.read();
        Ok(PyTensor {
            inner: lhs.sub(&rhs).map_err(to_py_err)?,
        })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = self.inner.read();
        let rhs = coerce_tracked(other)?;
        Ok(PyTensor {
            inner: lhs.mul(&rhs).map_err(to_py_err)?,
        })
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = coerce_tracked(other)?;
        let rhs = self.inner.read();
        Ok(PyTensor {
            inner: lhs.mul(&rhs).map_err(to_py_err)?,
        })
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = self.inner.read();
        let rhs = coerce_tracked(other)?;
        Ok(PyTensor {
            inner: lhs.div(&rhs).map_err(to_py_err)?,
        })
    }

    fn __matmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let lhs = self.inner.read();
        let rhs = coerce_tracked(other)?;
        Ok(PyTensor {
            inner: lhs.matmul(&rhs).map_err(to_py_err)?,
        })
    }

    fn __neg__(&self) -> PyResult<PyTensor> {
        Ok(PyTensor {
            inner: self.inner.read().neg().map_err(to_py_err)?,
        })
    }

    fn __pow__(&self, exp: f32, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyTensor> {
        Ok(PyTensor {
            inner: self.inner.read().pow_scalar(exp).map_err(to_py_err)?,
        })
    }

    fn __repr__(&self) -> String {
        format!("{}", self.inner)
    }
}

/// Python context manager for `tf.GradientTape`.
#[pyclass(name = "GradientTape", unsendable)]
pub struct PyGradientTape {
    persistent: bool,
    tape: Option<GradientTape>,
}

fn extract_source_id(obj: &Bound<'_, PyAny>) -> PyResult<TensorId> {
    if let Ok(t) = obj.extract::<PyRef<'_, PyTensor>>() {
        return Ok(t.inner.id());
    }
    if let Ok(v) = obj.extract::<PyRef<'_, PyVariable>>() {
        return Ok(v.inner.id());
    }
    Err(PyValueError::new_err(
        "gradient source must be a Tensor or Variable",
    ))
}

#[pymethods]
impl PyGradientTape {
    #[new]
    #[pyo3(signature = (persistent = false))]
    fn new(persistent: bool) -> Self {
        Self {
            persistent,
            tape: None,
        }
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.tape = Some(GradientTape::with_options(slf.persistent));
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc_value = None, _traceback = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) {
        if let Some(ref tape) = self.tape {
            tape.stop_recording();
        }
    }

    fn watch(&self, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        let tape = self.tape.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("GradientTape must be used inside a `with` block")
        })?;
        if let Ok(t) = obj.extract::<PyRef<'_, PyTensor>>() {
            tape.watch(&t.inner);
            return Ok(());
        }
        if let Ok(v) = obj.extract::<PyRef<'_, PyVariable>>() {
            tape.watch_variable(&v.inner);
            return Ok(());
        }
        Err(PyValueError::new_err("watch() expects a Tensor or Variable"))
    }

    fn gradient(
        &self,
        py: Python<'_>,
        target: &PyTensor,
        sources: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject> {
        let tape = self.tape.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("GradientTape was never entered via `with`")
        })?;
        if let Ok(list) = sources.downcast::<PyList>() {
            let mut ids = Vec::with_capacity(list.len());
            for item in list.iter() {
                ids.push(extract_source_id(&item)?);
            }
            let grads = tape.gradients(&target.inner, &ids).map_err(to_py_err)?;
            let py_grads: Vec<Option<PyTensor>> = grads
                .into_iter()
                .map(|g| {
                    g.map(|t| PyTensor {
                        inner: TrackedTensor::constant(t),
                    })
                })
                .collect();
            return Ok(PyList::new(py, py_grads)?.into_any().unbind());
        }
        let id = extract_source_id(sources)?;
        let grad = tape.gradient_one(&target.inner, id).map_err(to_py_err)?;
        match grad {
            Some(t) => Ok(Py::new(
                py,
                PyTensor {
                    inner: TrackedTensor::constant(t),
                },
            )?
            .into_any()),
            None => Ok(py.None()),
        }
    }
}

/// Keras-style Sequential model exposed to Python (`tf.keras.Sequential`).
#[pyclass(name = "Sequential")]
pub struct PySequential {
    inner: Arc<Mutex<Sequential>>,
}

#[pymethods]
impl PySequential {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Sequential::new())),
        }
    }

    #[pyo3(signature = (in_features, out_features, activation = None))]
    fn add_dense(
        &self,
        in_features: usize,
        out_features: usize,
        activation: Option<&str>,
    ) -> PyResult<()> {
        let act = parse_activation(activation)?;
        self.inner
            .lock()
            .unwrap()
            .add(Dense::new(in_features, out_features, act));
        Ok(())
    }

    #[pyo3(signature = (in_channels, out_channels, kernel_size, strides = (1, 1), padding = "VALID", activation = None))]
    fn add_conv2d(
        &self,
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
        strides: (usize, usize),
        padding: &str,
        activation: Option<&str>,
    ) -> PyResult<()> {
        let pad = parse_padding(padding)?;
        let act = parse_activation(activation)?;
        self.inner.lock().unwrap().add(Conv2D::new(
            in_channels,
            out_channels,
            [kernel_size.0, kernel_size.1],
            [strides.0, strides.1],
            pad,
            act,
        ));
        Ok(())
    }

    #[pyo3(signature = (pool_size = (2, 2), strides = (2, 2), padding = "VALID"))]
    fn add_max_pool2d(
        &self,
        pool_size: (usize, usize),
        strides: (usize, usize),
        padding: &str,
    ) -> PyResult<()> {
        let pad = parse_padding(padding)?;
        self.inner.lock().unwrap().add(MaxPool2D::new(
            [pool_size.0, pool_size.1],
            [strides.0, strides.1],
            pad,
        ));
        Ok(())
    }

    fn add_flatten(&self) {
        self.inner.lock().unwrap().add(Flatten::new());
    }

    fn add_dropout(&self, rate: f32) {
        self.inner.lock().unwrap().add(Dropout::new(rate));
    }

    #[pyo3(signature = (features, epsilon = 1e-5))]
    fn add_layer_norm(&self, features: usize, epsilon: f32) {
        self.inner
            .lock()
            .unwrap()
            .add(LayerNorm::new(features, epsilon));
    }

    fn summary(&self) -> String {
        self.inner.lock().unwrap().summary()
    }

    fn count_params(&self) -> usize {
        self.inner.lock().unwrap().count_params()
    }

    fn trainable_variables(&self) -> Vec<PyVariable> {
        self.inner
            .lock()
            .unwrap()
            .trainable_variables()
            .into_iter()
            .map(|v| PyVariable { inner: v })
            .collect()
    }

    #[pyo3(signature = (x, training = false))]
    fn __call__(&self, x: &Bound<'_, PyAny>, training: bool) -> PyResult<PyTensor> {
        let tx = coerce_tracked(x)?;
        let out = self
            .inner
            .lock()
            .unwrap()
            .forward(&tx, training)
            .map_err(to_py_err)?;
        Ok(PyTensor { inner: out })
    }

    fn predict(&self, x: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let tx = coerce_tracked(x)?.into_tensor();
        let out = self
            .inner
            .lock()
            .unwrap()
            .predict(&tx)
            .map_err(to_py_err)?;
        Ok(PyTensor {
            inner: TrackedTensor::constant(out),
        })
    }

    #[pyo3(signature = (x, y, loss = "mse", optimizer = "adam", learning_rate = 0.001, epochs = 10, batch_size = 32, shuffle = true, verbose = false))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        loss: &str,
        optimizer: &str,
        learning_rate: f32,
        epochs: usize,
        batch_size: usize,
        shuffle: bool,
        verbose: bool,
    ) -> PyResult<Vec<f32>> {
        let x_t = coerce_tracked(x)?.into_tensor();
        let y_t = coerce_tracked(y)?.into_tensor();
        let loss_box: Box<dyn Loss> = match loss.to_lowercase().as_str() {
            "mse" | "mean_squared_error" => Box::new(MeanSquaredError),
            "bce" | "binary_crossentropy" => Box::new(BinaryCrossentropy::new(false)),
            "bce_logits" => Box::new(BinaryCrossentropy::new(true)),
            "categorical_crossentropy" => Box::new(CategoricalCrossentropy::new(true)),
            "sparse_categorical_crossentropy" => Box::new(SparseCategoricalCrossentropy::new(true)),
            other => {
                return Err(PyValueError::new_err(format!("Unknown loss '{other}'")));
            }
        };
        let mut opt_box: Box<dyn Optimizer> = match optimizer.to_lowercase().as_str() {
            "sgd" => Box::new(SGD::new(learning_rate)),
            "adam" => Box::new(Adam::new(learning_rate)),
            "rmsprop" => Box::new(RMSprop::new(learning_rate)),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown optimizer '{other}'"
                )));
            }
        };
        let history = self
            .inner
            .lock()
            .unwrap()
            .fit(
                &x_t,
                &y_t,
                loss_box.as_ref(),
                opt_box.as_mut(),
                epochs,
                batch_size,
                shuffle,
                verbose,
            )
            .map_err(to_py_err)?;
        Ok(history.losses)
    }

    fn evaluate_accuracy(&self, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f32> {
        let x_t = coerce_tracked(x)?.into_tensor();
        let y_t = coerce_tracked(y)?.into_tensor();
        self.inner
            .lock()
            .unwrap()
            .evaluate_accuracy(&x_t, &y_t)
            .map_err(to_py_err)
    }

    fn save_weights(&self, path: &str) -> PyResult<()> {
        self.inner
            .lock()
            .unwrap()
            .save_weights(path)
            .map_err(to_py_err)
    }

    fn load_weights(&self, path: &str) -> PyResult<()> {
        self.inner
            .lock()
            .unwrap()
            .load_weights(path)
            .map_err(to_py_err)
    }
}

// ---- Module-level functional helpers ----

#[pyfunction]
fn constant(data: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: coerce_tracked(data)?,
    })
}

#[pyfunction]
fn zeros(shape: Vec<usize>) -> PyTensor {
    PyTensor {
        inner: TrackedTensor::constant(Tensor::zeros(shape)),
    }
}

#[pyfunction]
fn ones(shape: Vec<usize>) -> PyTensor {
    PyTensor {
        inner: TrackedTensor::constant(Tensor::ones(shape)),
    }
}

#[pyfunction]
#[pyo3(signature = (shape, mean = 0.0, stddev = 1.0))]
fn random_normal(shape: Vec<usize>, mean: f32, stddev: f32) -> PyTensor {
    PyTensor {
        inner: TrackedTensor::constant(Tensor::rand_normal(shape, mean, stddev)),
    }
}

#[pyfunction]
#[pyo3(signature = (shape, minval = 0.0, maxval = 1.0))]
fn random_uniform(shape: Vec<usize>, minval: f32, maxval: f32) -> PyTensor {
    PyTensor {
        inner: TrackedTensor::constant(Tensor::rand_uniform(shape, minval, maxval)),
    }
}

#[pyfunction]
fn set_seed(seed: u64) {
    tf_core::set_global_seed(seed);
}

#[pyfunction]
fn matmul(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    let ta = coerce_tracked(a)?;
    let tb = coerce_tracked(b)?;
    Ok(PyTensor {
        inner: ta.matmul(&tb).map_err(to_py_err)?,
    })
}

#[pyfunction]
fn relu(x: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    let tx = coerce_tracked(x)?;
    Ok(PyTensor {
        inner: tx.relu().map_err(to_py_err)?,
    })
}

#[pyfunction]
fn sigmoid(x: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    let tx = coerce_tracked(x)?;
    Ok(PyTensor {
        inner: tx.sigmoid().map_err(to_py_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, axis = -1))]
fn softmax(x: &Bound<'_, PyAny>, axis: isize) -> PyResult<PyTensor> {
    let tx = coerce_tracked(x)?;
    Ok(PyTensor {
        inner: tx.softmax(axis).map_err(to_py_err)?,
    })
}

#[pymodule]
fn _tensorflow_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyVariable>()?;
    m.add_class::<PyGradientTape>()?;
    m.add_class::<PySequential>()?;
    m.add_function(wrap_pyfunction!(constant, m)?)?;
    m.add_function(wrap_pyfunction!(zeros, m)?)?;
    m.add_function(wrap_pyfunction!(ones, m)?)?;
    m.add_function(wrap_pyfunction!(random_normal, m)?)?;
    m.add_function(wrap_pyfunction!(random_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(set_seed, m)?)?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(relu, m)?)?;
    m.add_function(wrap_pyfunction!(sigmoid, m)?)?;
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    Ok(())
}
