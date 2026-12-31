# tensorflow-rs

An independent, experimental CPU tensor library written in Rust with Python bindings.
Use a TensorFlow-inspired API to inspect gradients or train small models. The extension
runs without the TensorFlow runtime. NumPy is optional for array export.

```python
import tensorflow_rs as tf

x = tf.Variable(3.0)
with tf.GradientTape() as tape:
    y = x * x + 2.0 * x + 1.0
assert tape.gradient(y, x).item() == 8.0
```

Build from the repository root with `python -m pip install ./crates/tf-python`
in a virtual environment with a Rust toolchain available. Use float32 inputs for
training. The implemented API is a subset and the JSON checkpoints are project-specific.

[Examples](https://github.com/ngophatneknha/tensorflow-rust/tree/main/crates/tf-python/examples)
· [Vietnamese guide](https://github.com/ngophatneknha/tensorflow-rust/blob/main/docs/05-functional-training.md)
· [Apache-2.0](https://github.com/ngophatneknha/tensorflow-rust/blob/main/LICENSE)
