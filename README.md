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

### Key Features Implemented (Phase 1 + Milestone 2)

- **Core Tensor Engine & Memory Pool (`tf-core`)**
  - **Multi-DType Storage**: Full 8-type lattice (`F16`, `BF16`, `F32`, `F64`, `I32`, `I64`, `U8`, `Bool`) with native 64-bit precision paths, zero-dependency IEEE-754 `f16`/`bf16` conversions, and `Tensor::cast`.
  - **`BFCAllocator` + Copy-on-Write (`Arc::make_mut`)**: Power-of-2 best-fit memory pool with runtime stats (`BFCAllocator::global().stats()`) and zero-allocation in-place ops (`relu_inplace`, `sub_inplace`, `mul_scalar_inplace`) when uniquely owned.
  - **Fancy Slicing, Boolean Masking & `einsum`**: `SliceArg` supporting negative indices, negative steps (`::-1`), `NewAxis`, `Ellipsis`, `boolean_mask`, and general Einstein summation (`Tensor::einsum("bhqd,bhkd->bhqk", ...)` with fast batched-matmul contraction).
  - Pure-Rust multi-threaded **CPU Backend** (`Rayon` parallelism, blocked `matmul` for 2D & batched N-D, NHWC `conv2d` and `max_pool2d` with exact analytical backward kernels) behind an extensible `Backend` trait.

- **Automatic Differentiation (`tf-autograd`)**
  - **Higher-Order `GradientTape`**: Arbitrary N-th order differentiation via nested tapes (`d²y/dx²`, `d³y/dx³`, Hessians, WGAN-GP, PINNs), plus single-use & `persistent` modes.
  - **`custom_gradient`** (`@tf.custom_gradient` / Straight-Through Estimator), full **`jacobian`**, differentiable **`einsum`**, and **Forward-Mode AD** (`DualTensor` / `forward_jvp`).

- **Keras-like High-Level API (`tf-nn` / `tf_rs::keras`)**
  - Layers: `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `LayerNorm`, `ActivationLayer`.
  - Initializers: `GlorotUniform` (Xavier), `HeNormal`, `RandomNormal`, `RandomUniform`, `Zeros`, `Ones`.
  - Losses: `MeanSquaredError`, `BinaryCrossentropy`, `CategoricalCrossentropy`, `SparseCategoricalCrossentropy`.
  - Optimizers: `SGD` (with momentum & weight decay), `Adam` / `AdamW`, `RMSprop`.
  - `Sequential` model with `summary()`, `fit()`, `predict()`, `evaluate_loss()`, `evaluate_accuracy()`, and JSON weight checkpoints (`save_weights` / `load_weights`).

- **Static Computational Graph Foundation (`tf-graph`)**
  - Static DAG IR (`Graph`, `Node`, `OpKind`) with **Constant Folding**, **Dead Code Elimination**, and topological graph execution.

- **Python Bindings (`tf-python` / `tensorflow_rs`)**
  - Native PyO3 extension with **PEP-3118 Buffer Protocol** (fast import from NumPy `ndarray`, `array.array`, `memoryview` + `.numpy()` / `.to_bytes()` export), Python fancy slicing (`t[1:3, ::-2, None]`, `t[..., -1]`, `t[t > 3.0]`), nested higher-order `GradientTape`, `tape.jacobian`, `tf.einsum`, `tf.autodiff.DualTensor`, and **GIL release (`allow_threads`)** during `fit`/`predict`.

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

## Documentation & Developer Guides

Bộ tài liệu chi tiết dành cho việc tự đọc hiểu codebase và phát triển tiếp các Milestone sau:

| Tài liệu | Nội dung |
|---|---|
| [docs/README.md](docs/README.md) | Mục lục tổng hợp toàn bộ tài liệu kỹ thuật |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Bản đồ 12 phân hệ TensorFlow, phân tích gap & lộ trình 5 Milestone |
| [docs/01-codebase-guide.md](docs/01-codebase-guide.md) | Giải phẫu chi tiết 6 crates, strided views, COW, `BFCAllocator`, higher-order `GradientTape` & luồng training |
| [docs/02-how-to-extend.md](docs/02-how-to-extend.md) | Cẩm nang từng bước: thêm Op mới (5 tầng + gradient check), thêm Layer, viết GPU Backend, expose PyO3 |
| [docs/03-milestone-guides.md](docs/03-milestone-guides.md) | Bản thiết kế kỹ thuật (RFC) cho **Milestone 3, 4 & 5** (Functional API, Transformer, `tf.data` prefetch, TensorBoard `.tfevents`, `wgpu` GPU, `@tf.function` + Fusion, Safetensors/ONNX, Quantization, Distributed) |
| [docs/04-api-reference.md](docs/04-api-reference.md) | Bảng tra cứu đầy đủ API Rust (`tf_rs`) & Python (`tensorflow_rs`) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Quy trình cài đặt, build/test Rust & Python (`maturin`), quy ước code & commit |
