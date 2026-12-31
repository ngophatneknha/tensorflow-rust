# tensorflow-rust (`tf-rs` / `tensorflow_rs`)

A clean-room, modular reimplementation of **TensorFlow** written from scratch in **Rust**, with native **Python bindings** (`PyO3` / `maturin`) that expose a TensorFlow/Keras-compatible API (`import tensorflow_rs as tf`).

---

## Architecture Overview

`tensorflow-rust` is organized as a layered Cargo workspace mirroring TensorFlow's real architecture:

```
tensorflow-rust/
├── crates/
│   ├── tf-core/        # N-D Tensor, Shape, Strides, Broadcasting, DType, Device, Backend trait + CPU Backend
│   ├── tf-autograd/    # Dynamic Reverse-Mode Autodiff (tf.GradientTape & tf.Variable)
│   ├── tf-nn/          # Keras-like API (Dense, Conv2D, MaxPool2D, Dropout, LayerNorm, Losses, SGD/Adam/RMSprop, Sequential)
│   ├── tf-graph/       # Static Computational Graph IR, Constant Folding, Dead Code Elimination & Executor
│   ├── tf-rs/          # Unified Rust facade crate (`tf_rs`) + runnable training examples
│   └── tf-python/      # PyO3 + maturin Python extension (`import tensorflow_rs as tf`)
├── ARCHITECTURE.md     # Deep design document & multi-phase TensorFlow parity roadmap
└── README.md
```

### Key Features Implemented (Phase 1)

- **Core Tensor Engine (`tf-core`)**
  - N-dimensional strided `Tensor` with reference-counted storage (`Arc`) and zero-copy views (`transpose`, `permute`, `squeeze`, `expand_dims`, `broadcast_to`, `slice_rows`, contiguous `reshape` with `-1` inference).
  - Full NumPy/TensorFlow broadcasting for all elementwise operations.
  - Pure-Rust multi-threaded **CPU Backend** (`Rayon` parallelism for large workloads, sequential zero-overhead fast paths for small tensors, cache-friendly `i-k-j` tiled `matmul` supporting 2D & batched N-D tensors).
  - TensorFlow-standard **NHWC** `conv2d` and `max_pool2d` (`VALID` & `SAME` padding) with exact analytical backward kernels.
  - Extensible `Backend` trait designed for plugging in `wgpu` / `CUDA` GPU backends in future phases without touching autograd or Keras layers.
  - Zero-dependency deterministic PRNG (`SplitMix64` + `Xoshiro256++`) with `set_global_seed`.

- **Automatic Differentiation (`tf-autograd`)**
  - Thread-local `GradientTape` (single-use and `persistent` modes) matching `tf.GradientTape` semantics.
  - Mutable `Variable` (`tf.Variable`) automatically watched on read by active tapes.
  - Exact VJP (Vector-Jacobian Product) rules with broadcast un-reduction (`unbroadcast_to`) across arithmetic, activations (`ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, `Softmax`, `LogSoftmax`), reductions (`sum`, `mean`), `matmul`, `reshape`, `permute`, `conv2d`, and `max_pool2d`.

- **Keras-like High-Level API (`tf-nn` / `tf_rs::keras`)**
  - Layers: `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `LayerNorm`, `ActivationLayer`.
  - Initializers: `GlorotUniform` (Xavier), `HeNormal`, `RandomNormal`, `RandomUniform`, `Zeros`, `Ones`.
  - Losses: `MeanSquaredError`, `BinaryCrossentropy`, `CategoricalCrossentropy`, `SparseCategoricalCrossentropy`.
  - Optimizers: `SGD` (with momentum & weight decay), `Adam` / `AdamW`, `RMSprop`.
  - `Sequential` model with `summary()`, `fit()`, `predict()`, `evaluate_loss()`, `evaluate_accuracy()`, and JSON weight checkpoints (`save_weights` / `load_weights`).
  - `Dataset::from_tensor_slices` with mini-batching and shuffling.

- **Static Computational Graph Foundation (`tf-graph`)**
  - Static DAG IR (`Graph`, `Node`, `OpKind`) with **Constant Folding**, **Dead Code Elimination**, and topological graph execution.

- **Python Bindings (`tf-python` / `tensorflow_rs`)**
  - Native PyO3 extension module exposing `tf.constant`, `tf.Variable`, `with tf.GradientTape() as tape:`, `tf.matmul`, `tf.nn.*`, and `tf.keras.Sequential`.

---

## Quickstart

### 1. Run Rust Tests & Examples

```bash
# Run full workspace unit & integration tests (including numerical gradient checks)
cargo test --workspace --exclude tf-python

# Run included training examples
cargo run -p tf-rs --example linear_regression
cargo run -p tf-rs --example xor
cargo run -p tf-rs --example mlp_classifier
```

### 2. Build & Use from Python (`tensorflow_rs`)

```bash
pip install maturin
cd crates/tf-python
maturin develop --release
```

Then in Python:

```python
import tensorflow_rs as tf

tf.random.set_seed(42)

# Automatic differentiation with GradientTape
x = tf.Variable(3.0)
with tf.GradientTape() as tape:
    y = x * x + 2.0 * x + 1.0
print("dy/dx =", tape.gradient(y, x).item())  # 8.0

# Train an MLP on XOR using Keras-like Sequential API
X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
Y = [[0.0], [1.0], [1.0], [0.0]]

model = tf.keras.Sequential([
    tf.keras.layers.Dense(2, 8, activation="tanh"),
    tf.keras.layers.Dense(8, 1, activation="sigmoid"),
])
print(model.summary())
model.compile(optimizer="adam", loss="mse", learning_rate=0.05)
model.fit(X, Y, epochs=400, batch_size=4)
print("Predictions:", model.predict(X).to_list())
```

---

## Roadmap

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete technical architecture and multi-phase roadmap (GPU/wgpu/CUDA backends, multi-DType storage, `tf.function` tracing & kernel fusion, SavedModel/ONNX export, and distributed training).
