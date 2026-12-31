use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyImportError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyEllipsis, PyList, PySlice, PyTuple};
use std::sync::{Arc, Mutex};
use tf_autograd::{DualTensor, GradientTape, TensorId, TrackedTensor, Variable};
use tf_core::{BFCAllocator, CpuBuffer, DType, Padding, SliceArg, Tensor, TfError};
use tf_nn::{
    Activation, ActivationLayer, Adam, BinaryCrossentropy, CategoricalCrossentropy, Conv2D, Dense,
    Dropout, FitOptions, Flatten, FunctionalModel, Layer, LayerNorm, Loss, MaxPool2D,
    MeanSquaredError, Model, Optimizer, RMSprop, Sequential, SparseCategoricalCrossentropy,
    SymbolicNode, SGD,
};

fn to_py_err(e: TfError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_dtype(dtype: Option<&str>) -> PyResult<Option<DType>> {
    match dtype {
        None => Ok(None),
        Some(s) => DType::from_name(s)
            .map(Some)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown dtype '{s}'"))),
    }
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

/// Fast PEP-3118 Buffer Protocol import (zero-boxing direct read from NumPy `ndarray`,
/// `array.array`, `memoryview`, etc.), preserving exact shape & DType.
fn try_extract_from_buffer(obj: &Bound<'_, PyAny>) -> Option<PyResult<Tensor>> {
    let py = obj.py();
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        let shape: Vec<usize> = buf.shape().to_vec();
        return Some(
            buf.to_vec(py)
                .and_then(|v| Tensor::from_vec(v, shape).map_err(to_py_err)),
        );
    }
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        let shape: Vec<usize> = buf.shape().to_vec();
        return Some(
            buf.to_vec(py)
                .and_then(|v| Tensor::from_vec_f64(v, shape).map_err(to_py_err)),
        );
    }
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        let shape: Vec<usize> = buf.shape().to_vec();
        return Some(
            buf.to_vec(py)
                .and_then(|v| Tensor::from_vec_i64(v, shape).map_err(to_py_err)),
        );
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        let shape: Vec<usize> = buf.shape().to_vec();
        return Some(
            buf.to_vec(py)
                .and_then(|v| Tensor::from_vec_i32(v, shape).map_err(to_py_err)),
        );
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        let shape: Vec<usize> = buf.shape().to_vec();
        let is_bool = buf.format().to_bytes() == b"?";
        return Some(buf.to_vec(py).and_then(|v| {
            if is_bool {
                Tensor::from_vec_bool(v.into_iter().map(|b| b != 0).collect(), shape)
                    .map_err(to_py_err)
            } else {
                Tensor::from_vec_u8(v, shape).map_err(to_py_err)
            }
        }));
    }
    None
}

/// Recursively extract nested Python numbers/lists into flat `Vec<f64>` and `shape`.
fn extract_nested(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, Vec<usize>, bool)> {
    if let Ok(b) = obj.extract::<bool>() {
        return Ok((vec![if b { 1.0 } else { 0.0 }], vec![], true));
    }
    if let Ok(val) = obj.extract::<f64>() {
        return Ok((vec![val], vec![], false));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let len = list.len();
        if len == 0 {
            return Ok((vec![], vec![0], false));
        }
        let mut flat = Vec::new();
        let mut inner_shape: Option<Vec<usize>> = None;
        let mut all_bool = true;
        for item in list.iter() {
            let (sub_flat, sub_shape, sub_bool) = extract_nested(&item)?;
            all_bool &= sub_bool;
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
        return Ok((flat, shape, all_bool));
    }
    if obj.hasattr("tolist")? {
        let as_list = obj.call_method0("tolist")?;
        return extract_nested(&as_list);
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        let n = seq.len();
        return Ok((seq, vec![n], false));
    }
    Err(PyValueError::new_err(
        "Expected a number, bool, nested Python list, or PEP-3118 buffer (NumPy array / memoryview)",
    ))
}

fn to_nested_py_f64(py: Python<'_>, data: &[f64], shape: &[usize]) -> PyResult<PyObject> {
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
        let sub = to_nested_py_f64(py, &data[i * stride..(i + 1) * stride], &shape[1..])?;
        items.push(sub);
    }
    Ok(PyList::new(py, items)?.into_any().unbind())
}

fn to_nested_py_f32(py: Python<'_>, data: &[f32], shape: &[usize]) -> PyResult<PyObject> {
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
        let sub = to_nested_py_f32(py, &data[i * stride..(i + 1) * stride], &shape[1..])?;
        items.push(sub);
    }
    Ok(PyList::new(py, items)?.into_any().unbind())
}

fn to_nested_py_bool(py: Python<'_>, data: &[bool], shape: &[usize]) -> PyResult<PyObject> {
    if shape.is_empty() {
        return Ok(data[0].into_pyobject(py)?.to_owned().into_any().unbind());
    }
    if shape.len() == 1 {
        let list = PyList::new(py, data)?;
        return Ok(list.into_any().unbind());
    }
    let dim = shape[0];
    let stride: usize = shape[1..].iter().product();
    let mut items = Vec::with_capacity(dim);
    for i in 0..dim {
        let sub = to_nested_py_bool(py, &data[i * stride..(i + 1) * stride], &shape[1..])?;
        items.push(sub);
    }
    Ok(PyList::new(py, items)?.into_any().unbind())
}

fn coerce_tracked_with_dtype(
    obj: &Bound<'_, PyAny>,
    dtype: Option<DType>,
) -> PyResult<TrackedTensor> {
    if let Ok(t) = obj.extract::<PyRef<'_, PyTensor>>() {
        return Ok(match dtype {
            Some(dt) if dt != t.inner.dtype() => t.inner.cast(dt),
            _ => t.inner.clone(),
        });
    }
    if let Ok(v) = obj.extract::<PyRef<'_, PyVariable>>() {
        let tr = v.inner.read();
        return Ok(match dtype {
            Some(dt) if dt != tr.dtype() => tr.cast(dt),
            _ => tr,
        });
    }
    // Fast PEP-3118 buffer path (NumPy ndarray, array.array, memoryview)
    if let Some(buf_res) = try_extract_from_buffer(obj) {
        let t = buf_res?;
        let t = match dtype {
            Some(dt) => t.cast(dt),
            None => t,
        };
        return Ok(TrackedTensor::constant(t));
    }
    // Fallback to nested Python list / scalar
    let (data_f64, shape, all_bool) = extract_nested(obj)?;
    let tensor = match dtype {
        Some(DType::F64) => Tensor::from_vec_f64(data_f64, shape).map_err(to_py_err)?,
        Some(DType::I64) => {
            Tensor::from_vec_i64(data_f64.into_iter().map(|x| x as i64).collect(), shape)
                .map_err(to_py_err)?
        }
        Some(DType::I32) => {
            Tensor::from_vec_i32(data_f64.into_iter().map(|x| x as i32).collect(), shape)
                .map_err(to_py_err)?
        }
        Some(DType::U8) => {
            Tensor::from_vec_u8(data_f64.into_iter().map(|x| x as u8).collect(), shape)
                .map_err(to_py_err)?
        }
        Some(DType::Bool) => {
            Tensor::from_vec_bool(data_f64.into_iter().map(|x| x != 0.0).collect(), shape)
                .map_err(to_py_err)?
        }
        Some(dt) => Tensor::from_vec(data_f64.into_iter().map(|x| x as f32).collect(), shape)
            .map_err(to_py_err)?
            .cast(dt),
        None if all_bool => {
            Tensor::from_vec_bool(data_f64.into_iter().map(|x| x != 0.0).collect(), shape)
                .map_err(to_py_err)?
        }
        None => Tensor::from_vec(data_f64.into_iter().map(|x| x as f32).collect(), shape)
            .map_err(to_py_err)?,
    };
    Ok(TrackedTensor::constant(tensor))
}

fn coerce_tracked(obj: &Bound<'_, PyAny>) -> PyResult<TrackedTensor> {
    coerce_tracked_with_dtype(obj, None)
}

fn parse_single_slice_arg(item: &Bound<'_, PyAny>) -> PyResult<SliceArg> {
    if item.is_none() {
        return Ok(SliceArg::NewAxis);
    }
    if item.is_instance_of::<PyEllipsis>() {
        return Ok(SliceArg::Ellipsis);
    }
    if let Ok(idx) = item.extract::<isize>() {
        return Ok(SliceArg::Index(idx));
    }
    if let Ok(sl) = item.downcast::<PySlice>() {
        let start: Option<isize> = sl.getattr("start")?.extract()?;
        let stop: Option<isize> = sl.getattr("stop")?.extract()?;
        let step: Option<isize> = sl.getattr("step")?.extract()?;
        let step_val = step.unwrap_or(1);
        if start.is_none() && stop.is_none() && step_val == 1 {
            return Ok(SliceArg::Full);
        }
        return Ok(SliceArg::Range {
            start,
            stop,
            step: step_val,
        });
    }
    Err(PyValueError::new_err(
        "Unsupported index type: expected int, slice, None, Ellipsis, or boolean Tensor",
    ))
}

fn tensor_raw_bytes<'py>(py: Python<'py>, t: &Tensor) -> PyResult<Bound<'py, PyBytes>> {
    let c = t.contiguous().map_err(to_py_err)?;
    let n = c.numel();
    match c.dtype() {
        DType::F32 => {
            let v = c.to_vec().map_err(to_py_err)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, n * std::mem::size_of::<f32>())
            };
            Ok(PyBytes::new(py, bytes))
        }
        DType::F64 => {
            let v = c.to_vec_f64().map_err(to_py_err)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, n * std::mem::size_of::<f64>())
            };
            Ok(PyBytes::new(py, bytes))
        }
        DType::I64 => {
            let v = c.to_vec_i64().map_err(to_py_err)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, n * std::mem::size_of::<i64>())
            };
            Ok(PyBytes::new(py, bytes))
        }
        DType::I32 => {
            let v: Vec<i32> = c
                .to_vec_i64()
                .map_err(to_py_err)?
                .into_iter()
                .map(|x| x as i32)
                .collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, n * std::mem::size_of::<i32>())
            };
            Ok(PyBytes::new(py, bytes))
        }
        DType::U8 => {
            let v: Vec<u8> = c
                .to_vec_i64()
                .map_err(to_py_err)?
                .into_iter()
                .map(|x| x as u8)
                .collect();
            Ok(PyBytes::new(py, &v))
        }
        DType::Bool => {
            let v: Vec<u8> = c
                .to_vec_bool()
                .map_err(to_py_err)?
                .into_iter()
                .map(|b| b as u8)
                .collect();
            Ok(PyBytes::new(py, &v))
        }
        DType::F16 | DType::BF16 => {
            let v = c.to_vec().map_err(to_py_err)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, n * std::mem::size_of::<f32>())
            };
            Ok(PyBytes::new(py, bytes))
        }
    }
}

/// Python Tensor (`tf.Tensor`), supporting Multi-DType, PEP-3118 buffer import,
/// fancy slicing (`t[1:4, :, ::-1, None]`), boolean masking, and higher-order `GradientTape`.
#[pyclass(name = "Tensor")]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: TrackedTensor,
}

#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (data, dtype = None))]
    fn new(data: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<Self> {
        let dt = parse_dtype(dtype)?;
        Ok(Self {
            inner: coerce_tracked_with_dtype(data, dt)?,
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
        self.inner.dtype().name()
    }

    fn cast(&self, dtype: &str) -> PyResult<Self> {
        let dt = DType::from_name(dtype)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown dtype '{dtype}'")))?;
        Ok(Self {
            inner: self.inner.cast(dt),
        })
    }

    fn to_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let t = self.inner.tensor();
        match t.dtype() {
            DType::F64 => {
                let vals = t.to_vec_f64().map_err(to_py_err)?;
                to_nested_py_f64(py, &vals, t.dims())
            }
            DType::Bool => {
                let vals = t.to_vec_bool().map_err(to_py_err)?;
                to_nested_py_bool(py, &vals, t.dims())
            }
            _ => {
                let vals = t.to_vec().map_err(to_py_err)?;
                to_nested_py_f32(py, &vals, t.dims())
            }
        }
    }

    /// Export raw contiguous bytes (compatible with `memoryview` & `numpy.frombuffer`).
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        tensor_raw_bytes(py, self.inner.tensor())
    }

    /// Export as a NumPy `ndarray` via raw buffer (requires `numpy` installed in Python).
    fn numpy(&self, py: Python<'_>) -> PyResult<PyObject> {
        let np = py.import("numpy").map_err(|_| {
            PyImportError::new_err("numpy is not installed; use .to_list() or .to_bytes()")
        })?;
        let raw = tensor_raw_bytes(py, self.inner.tensor())?;
        let np_dtype = match self.inner.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => "float32",
            DType::F64 => "float64",
            DType::I64 => "int64",
            DType::I32 => "int32",
            DType::U8 => "uint8",
            DType::Bool => "bool",
        };
        let flat = np.call_method1("frombuffer", (raw, np_dtype))?;
        let reshaped = flat.call_method1("reshape", (self.shape(),))?;
        Ok(reshaped.call_method0("copy")?.unbind())
    }

    fn item(&self) -> PyResult<f64> {
        self.inner.tensor().to_scalar_f64().map_err(to_py_err)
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

    /// Matrix multiplication releasing the Python GIL during Rust compute.
    fn matmul(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        let lhs = self.inner.clone();
        // allow_threads releases the GIL on this thread, preserving thread-local tapes.
        let inner = py.allow_threads(|| lhs.matmul(&rhs)).map_err(to_py_err)?;
        Ok(Self { inner })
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
            None if keepdims => {
                let axes: Vec<_> = (0..self.inner.rank() as isize).collect();
                self.inner.sum_axes(&axes, true).map_err(to_py_err)?
            }
            None => self.inner.sum().map_err(to_py_err)?,
            Some(ax) => self.inner.sum_axes(&[ax], keepdims).map_err(to_py_err)?,
        };
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (axis = None, keepdims = false))]
    fn mean(&self, axis: Option<isize>, keepdims: bool) -> PyResult<Self> {
        let out = match axis {
            None if keepdims => {
                let axes: Vec<_> = (0..self.inner.rank() as isize).collect();
                self.inner.mean_axes(&axes, true).map_err(to_py_err)?
            }
            None => self.inner.mean().map_err(to_py_err)?,
            Some(ax) => self.inner.mean_axes(&[ax], keepdims).map_err(to_py_err)?,
        };
        Ok(Self { inner: out })
    }

    /// Fancy Python slicing (`t[1:4, :, ::-1, None]`, `t[..., -1]`) and boolean masking (`t[mask]`).
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(mask_t) = key.extract::<PyRef<'_, PyTensor>>() {
            return Ok(Self {
                inner: self
                    .inner
                    .boolean_mask(mask_t.inner.tensor())
                    .map_err(to_py_err)?,
            });
        }
        let specs: Vec<SliceArg> = if let Ok(tuple) = key.downcast::<PyTuple>() {
            let mut v = Vec::with_capacity(tuple.len());
            for item in tuple.iter() {
                v.push(parse_single_slice_arg(&item)?);
            }
            v
        } else {
            vec![parse_single_slice_arg(key)?]
        };
        Ok(Self {
            inner: self.inner.slice(&specs).map_err(to_py_err)?,
        })
    }

    fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        let out = self
            .inner
            .tensor()
            .gt(rhs.tensor())
            .map_err(to_py_err)?
            .cast(DType::Bool);
        Ok(Self {
            inner: TrackedTensor::constant(out),
        })
    }

    fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = coerce_tracked(other)?;
        let out = self
            .inner
            .tensor()
            .lt(rhs.tensor())
            .map_err(to_py_err)?
            .cast(DType::Bool);
        Ok(Self {
            inner: TrackedTensor::constant(out),
        })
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

    fn __matmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.matmul(py, other)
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
    #[pyo3(signature = (initial_value, trainable = true, name = None, dtype = None))]
    fn new(
        initial_value: &Bound<'_, PyAny>,
        trainable: bool,
        name: Option<String>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let dt = parse_dtype(dtype)?;
        let t = coerce_tracked_with_dtype(initial_value, dt)?.into_tensor();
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
        PyTensor {
            inner: TrackedTensor::constant(self.inner.value()),
        }
        .to_list(py)
    }

    fn item(&self) -> PyResult<f64> {
        self.inner.value().to_scalar_f64().map_err(to_py_err)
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

/// Python context manager for `tf.GradientTape` supporting nested higher-order derivatives
/// (`d²y/dx²`, `d³y/dx³`) and full `jacobian`.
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
        Err(PyValueError::new_err(
            "watch() expects a Tensor or Variable",
        ))
    }

    /// Compute differentiable gradients (preserving outer tape tracking for higher-order AD).
    fn gradient(
        &self,
        py: Python<'_>,
        target: &PyTensor,
        sources: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject> {
        let tape = self
            .tape
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("GradientTape was never entered via `with`"))?;
        if let Ok(list) = sources.downcast::<PyList>() {
            let mut ids = Vec::with_capacity(list.len());
            for item in list.iter() {
                ids.push(extract_source_id(&item)?);
            }
            let grads = tape
                .gradients_tracked(&target.inner, &ids)
                .map_err(to_py_err)?;
            let py_grads: Vec<Option<PyTensor>> = grads
                .into_iter()
                .map(|g| g.map(|t| PyTensor { inner: t }))
                .collect();
            return Ok(PyList::new(py, py_grads)?.into_any().unbind());
        }
        let id = extract_source_id(sources)?;
        let grad = tape
            .gradient_one_tracked(&target.inner, id)
            .map_err(to_py_err)?;
        match grad {
            Some(t) => Ok(Py::new(py, PyTensor { inner: t })?.into_any()),
            None => Ok(py.None()),
        }
    }

    /// Compute full Jacobian `[...target.shape, ...source.shape]`.
    fn jacobian(&self, target: &PyTensor, source: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let tape = self
            .tape
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("GradientTape was never entered via `with`"))?;
        let src_tracked = if let Ok(t) = source.extract::<PyRef<'_, PyTensor>>() {
            t.inner.clone()
        } else if let Ok(v) = source.extract::<PyRef<'_, PyVariable>>() {
            v.inner.read()
        } else {
            return Err(PyValueError::new_err(
                "jacobian source must be Tensor or Variable",
            ));
        };
        let jac = tape
            .jacobian(&target.inner, &src_tracked)
            .map_err(to_py_err)?;
        Ok(PyTensor {
            inner: TrackedTensor::constant(jac),
        })
    }
}

/// Forward-mode Automatic Differentiation Dual Tensor (`DualTensor` / JVP).
#[pyclass(name = "DualTensor")]
#[derive(Clone)]
pub struct PyDualTensor {
    inner: DualTensor,
}

#[pymethods]
impl PyDualTensor {
    #[new]
    fn new(primal: &Bound<'_, PyAny>, tangent: &Bound<'_, PyAny>) -> PyResult<Self> {
        let p = coerce_tracked(primal)?.into_tensor();
        let t = coerce_tracked(tangent)?.into_tensor();
        Ok(Self {
            inner: DualTensor::new(p, t).map_err(to_py_err)?,
        })
    }

    #[getter]
    fn primal(&self) -> PyTensor {
        PyTensor {
            inner: TrackedTensor::constant(self.inner.primal.clone()),
        }
    }

    #[getter]
    fn jvp(&self) -> PyTensor {
        PyTensor {
            inner: TrackedTensor::constant(self.inner.tangent.clone()),
        }
    }

    fn __add__(&self, other: &PyDualTensor) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.add(&other.inner).map_err(to_py_err)?,
        })
    }

    fn __mul__(&self, other: &PyDualTensor) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.mul(&other.inner).map_err(to_py_err)?,
        })
    }

    fn __pow__(&self, exp: f32, _m: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.pow_scalar(exp).map_err(to_py_err)?,
        })
    }

    fn exp(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.exp().map_err(to_py_err)?,
        })
    }

    fn sin(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.sin().map_err(to_py_err)?,
        })
    }

    fn tanh(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.tanh().map_err(to_py_err)?,
        })
    }
}

fn training_components(
    loss: &str,
    optimizer: &str,
    learning_rate: f32,
) -> PyResult<(Box<dyn Loss>, Box<dyn Optimizer>)> {
    if !learning_rate.is_finite() || learning_rate < 0.0 {
        return Err(PyValueError::new_err(
            "learning_rate must be finite and nonnegative",
        ));
    }
    let loss_box: Box<dyn Loss> = match loss.to_lowercase().as_str() {
        "mse" | "mean_squared_error" => Box::new(MeanSquaredError),
        "bce" | "binary_crossentropy" => Box::new(BinaryCrossentropy::new(false)),
        "bce_logits" => Box::new(BinaryCrossentropy::new(true)),
        "categorical_crossentropy" => Box::new(CategoricalCrossentropy::new(true)),
        "sparse_categorical_crossentropy" => Box::new(SparseCategoricalCrossentropy::new(true)),
        other => return Err(PyValueError::new_err(format!("Unknown loss '{other}'"))),
    };
    let opt_box: Box<dyn Optimizer> = match optimizer.to_lowercase().as_str() {
        "sgd" => Box::new(SGD::new(learning_rate)),
        "adam" => Box::new(Adam::new(learning_rate)),
        "rmsprop" => Box::new(RMSprop::new(learning_rate)),
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown optimizer '{other}'"
            )));
        }
    };
    Ok((loss_box, opt_box))
}

mod functional;
use functional::{PyFunctional, PySharedLayer, PySymbolic};

/// Keras-style Sequential model exposed to Python (`tf.keras.Sequential`) with GIL release on `fit` & `predict`.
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
        if in_features == 0 || out_features == 0 {
            return Err(PyValueError::new_err("Dense dimensions must be positive"));
        }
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
        if [
            in_channels,
            out_channels,
            kernel_size.0,
            kernel_size.1,
            strides.0,
            strides.1,
        ]
        .contains(&0)
        {
            return Err(PyValueError::new_err(
                "Conv2D channels, kernel dimensions and strides must be positive",
            ));
        }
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
        if [pool_size.0, pool_size.1, strides.0, strides.1].contains(&0) {
            return Err(PyValueError::new_err(
                "pool dimensions and strides must be positive",
            ));
        }
        let pad = parse_padding(padding)?;
        self.inner.lock().unwrap().add(MaxPool2D::new(
            [pool_size.0, pool_size.1],
            [strides.0, strides.1],
            pad,
        ));
        Ok(())
    }

    fn add_activation(&self, activation: &str) -> PyResult<()> {
        let act = parse_activation(Some(activation))?;
        self.inner.lock().unwrap().add(ActivationLayer::new(act));
        Ok(())
    }

    fn take_layer(&self) -> PyResult<PySharedLayer> {
        let layer = self
            .inner
            .lock()
            .unwrap()
            .pop()
            .ok_or_else(|| PyValueError::new_err("empty layer spec"))?;
        Ok(PySharedLayer {
            layer: Arc::from(layer),
        })
    }

    fn add_flatten(&self) {
        self.inner.lock().unwrap().add(Flatten::new());
    }

    fn add_dropout(&self, rate: f32) -> PyResult<()> {
        if !(0.0..1.0).contains(&rate) {
            return Err(PyValueError::new_err("dropout rate must be in [0, 1)"));
        }
        self.inner.lock().unwrap().add(Dropout::new(rate));
        Ok(())
    }

    #[pyo3(signature = (features, epsilon = 1e-5))]
    fn add_layer_norm(&self, features: usize, epsilon: f32) -> PyResult<()> {
        if features == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(PyValueError::new_err(
                "features and epsilon must be positive and finite",
            ));
        }
        self.inner
            .lock()
            .unwrap()
            .add(LayerNorm::new(features, epsilon));
        Ok(())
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

    fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let tx = coerce_tracked(x)?.into_tensor();
        let inner = Arc::clone(&self.inner);
        let out = py
            .allow_threads(move || inner.lock().unwrap().predict(&tx))
            .map_err(to_py_err)?;
        Ok(PyTensor {
            inner: TrackedTensor::constant(out),
        })
    }

    #[pyo3(signature = (x, y, loss = "mse", optimizer = "adam", learning_rate = 0.001, epochs = 10, batch_size = 32, shuffle = true, verbose = false, prefetch = 0, log_dir = None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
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
        let x_t = coerce_tracked(x)?.into_tensor();
        let y_t = coerce_tracked(y)?.into_tensor();
        let (loss_box, mut opt_box) = training_components(loss, optimizer, learning_rate)?;
        let inner = Arc::clone(&self.inner);
        // Release the Python GIL during Rust multi-threaded training loop!
        let history = py
            .allow_threads(move || {
                Model::fit(
                    &*inner.lock().unwrap(),
                    &[x_t],
                    &[y_t],
                    loss_box.as_ref(),
                    opt_box.as_mut(),
                    FitOptions {
                        epochs,
                        batch_size,
                        shuffle,
                        verbose,
                        prefetch,
                        log_dir: log_dir.map(std::path::Path::new),
                    },
                )
            })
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
#[pyo3(signature = (data, dtype = None))]
fn constant(data: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<PyTensor> {
    let dt = parse_dtype(dtype)?;
    Ok(PyTensor {
        inner: coerce_tracked_with_dtype(data, dt)?,
    })
}

#[pyfunction]
fn cast(x: &Bound<'_, PyAny>, dtype: &str) -> PyResult<PyTensor> {
    let dt = DType::from_name(dtype)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown dtype '{dtype}'")))?;
    let tx = coerce_tracked(x)?;
    Ok(PyTensor { inner: tx.cast(dt) })
}

#[pyfunction]
#[pyo3(signature = (shape, dtype = None))]
fn zeros(shape: Vec<usize>, dtype: Option<&str>) -> PyResult<PyTensor> {
    let dt = parse_dtype(dtype)?;
    let t = Tensor::zeros(shape);
    let t = match dt {
        Some(d) => t.cast(d),
        None => t,
    };
    Ok(PyTensor {
        inner: TrackedTensor::constant(t),
    })
}

#[pyfunction]
#[pyo3(signature = (shape, dtype = None))]
fn ones(shape: Vec<usize>, dtype: Option<&str>) -> PyResult<PyTensor> {
    let dt = parse_dtype(dtype)?;
    let t = Tensor::ones(shape);
    let t = match dt {
        Some(d) => t.cast(d),
        None => t,
    };
    Ok(PyTensor {
        inner: TrackedTensor::constant(t),
    })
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
    PyTensor {
        inner: coerce_tracked(a)?,
    }
    .matmul(a.py(), b)
}

#[pyfunction]
#[pyo3(signature = (equation, *operands))]
fn einsum(equation: &str, operands: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
    let mut tracked_ops = Vec::with_capacity(operands.len());
    for item in operands.iter() {
        tracked_ops.push(coerce_tracked(&item)?);
    }
    let refs: Vec<&TrackedTensor> = tracked_ops.iter().collect();
    let out = TrackedTensor::einsum(equation, &refs).map_err(to_py_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn boolean_mask(tensor: &Bound<'_, PyAny>, mask: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    let t = coerce_tracked(tensor)?;
    let m = coerce_tracked(mask)?.into_tensor();
    Ok(PyTensor {
        inner: t.boolean_mask(&m).map_err(to_py_err)?,
    })
}

#[pyfunction]
fn allocator_stats<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let st = BFCAllocator::global().stats();
    let d = PyDict::new(py);
    d.set_item("num_allocs", st.num_allocs)?;
    d.set_item("pool_hits", st.pool_hits)?;
    d.set_item("pool_misses", st.pool_misses)?;
    d.set_item("bytes_in_use", st.bytes_in_use)?;
    d.set_item("peak_bytes_in_use", st.peak_bytes_in_use)?;
    d.set_item("cached_bytes", st.cached_bytes)?;
    Ok(d)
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

// Keep CpuBuffer imported only if needed
#[allow(dead_code)]
fn _check_cpu_buffer(_: &CpuBuffer) {}

#[pymodule]
fn _tensorflow_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyVariable>()?;
    m.add_class::<PyGradientTape>()?;
    m.add_class::<PyDualTensor>()?;
    m.add_class::<PySequential>()?;
    m.add_class::<PySymbolic>()?;
    m.add_class::<PyFunctional>()?;
    m.add_function(wrap_pyfunction!(functional::concat, m)?)?;
    m.add_function(wrap_pyfunction!(constant, m)?)?;
    m.add_function(wrap_pyfunction!(cast, m)?)?;
    m.add_function(wrap_pyfunction!(zeros, m)?)?;
    m.add_function(wrap_pyfunction!(ones, m)?)?;
    m.add_function(wrap_pyfunction!(random_normal, m)?)?;
    m.add_function(wrap_pyfunction!(random_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(set_seed, m)?)?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(einsum, m)?)?;
    m.add_function(wrap_pyfunction!(boolean_mask, m)?)?;
    m.add_function(wrap_pyfunction!(allocator_stats, m)?)?;
    m.add_function(wrap_pyfunction!(relu, m)?)?;
    m.add_function(wrap_pyfunction!(sigmoid, m)?)?;
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    Ok(())
}
