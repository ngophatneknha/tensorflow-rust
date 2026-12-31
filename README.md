# tensorflow-rust

**Train a small neural network on CPU and follow its gradients all the way down to the Rust kernels.**

`tf-rs` is an independent, experimental library for tensors and automatic differentiation.
The Python package `tensorflow_rs` calls the same Rust implementation through PyO3.
The API draws on TensorFlow and Keras. You can build and run the examples without installing TensorFlow.

[Hướng dẫn tiếng Việt](docs/README.md) · [Residual CNN walkthrough](docs/05-functional-training.md) · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

## Get the source

```sh
git clone https://github.com/ngophatneknha/tensorflow-rust.git
cd tensorflow-rust
```

For a pull request, check out its branch before running the commands below.
Use this checkout for both Rust and Python. These instructions build from local source.
Check the repository URL before using packages with similar names.

## Try the residual CNN

Start with stable Rust and a native linker. Run these commands from the repository root.

```sh
cargo run --locked -p tf-rs --example residual_cnn
cargo test --locked --workspace --exclude tf-python
```

To use the library from a neighboring Rust project, add
`tf-rs = { path = "../tensorflow-rust/crates/tf-rs" }` under `[dependencies]`
in that project's `Cargo.toml`. Import it as `tf_rs`. The
[crate documentation](crates/tf-rs/src/lib.rs) includes a scalar derivative example.

The [Rust example](crates/tf-rs/examples/residual_cnn.rs) creates twelve 6 × 6 images,
learns to distinguish vertical from horizontal lines, and repeats the predictions at lower
brightness. Its 626 trainable parameters fit in a small example you can inspect in one file.
The [Python example](crates/tf-python/examples/residual_cnn.py) builds the same network.

```text
                  ┌── Conv 3×3 + ReLU ── Conv 3×3 ──┐
image → Conv + ReLU                                 Add → ReLU → Flatten → Dense(2)
                  └─────────────────────────────────┘
```

Each example writes `train/loss` under `logs/`. With TensorBoard installed, run
`tensorboard --logdir=logs` to compare the runs. The dimmed images reuse the training
patterns. The example checks the training path and does not measure generalization.

## Python quickstart

Use CPython 3.9–3.13, stable Rust and a virtual environment. The pinned PyO3 version
limits the supported Python versions. From a checkout, create and activate a virtual environment.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell users activate with .\.venv\Scripts\Activate.ps1 instead
python -m pip install ./crates/tf-python
python crates/tf-python/examples/residual_cnn.py
```

To follow a derivative through the library, start here.

```python
import tensorflow_rs as tf

x = tf.Variable(3.0)
with tf.GradientTape() as tape:
    y = x * x + 2.0 * x + 1.0

assert tape.gradient(y, x).item() == 8.0
```

For a model with a skip connection, pass the **per-sample** shape to `Input`.
Dense layers take both the input and output widths explicitly.

```python
import tensorflow_rs as tf

tf.random.set_seed(42)
x = tf.keras.Input(shape=(2,))
hidden = tf.keras.layers.Dense(2, 8, activation="tanh")(x)
branch = tf.keras.layers.Dense(8, 2)(hidden)
model = tf.keras.Model(x, x + branch)
model.compile(optimizer="adam", loss="mse", learning_rate=0.01)

samples = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
targets = [[2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]
losses = model.fit(samples, targets, epochs=20, batch_size=2, prefetch=1)
assert model.predict(samples).shape == [3, 2]
```

On Windows, [`scripts/check.ps1`](scripts/check.ps1) builds a temporary Python package
and runs the checks without a global install. Use `.\scripts\check.ps1 -Examples` to
run both CNN examples.

## What works today

| Area | Available | Current limits |
|---|---|---|
| Tensors | Strided views, broadcasting, slicing, masking, batched matrix multiplication, einsum, eight storage dtypes | CPU execution. Use float32 for training. Several kernels, including matmul and reductions, compute internally in float32. |
| Differentiation | Reverse-mode tapes, nested derivatives, Jacobians, custom VJPs in Rust, forward-mode dual tensors | Higher derivatives depend on the operation. Cast and boolean masking detach gradients. Convolution and max-pool backward kernels support first derivatives. |
| Models | Sequential and functional graphs, shared layers, multi-input/output, Dense, Conv2D, pooling, dropout, normalization | A shared loss function is summed across outputs. Python creates a fresh optimizer for each fit call. |
| Training | SGD, Adam, RMSprop, bounded prefetch, TensorBoard scalar events | Input tensors and shuffled indices stay in memory. Checkpoints contain JSON weights in float32, without the optimizer or model topology. |
| Graphs | Rust DAG executor, constant folding and reachability pruning | No automatic tracing, GPU backend, SavedModel import or TensorFlow checkpoint interchange. |

This is a subset of the TensorFlow-style API. Public interfaces and file formats may change before 1.0.
See the [numerical and compatibility notes](docs/06-quality.md) for validated cases.

## Explore the implementation

| Crate | Start here |
|---|---|
| [tf-core](crates/tf-core/src/tensor.rs) | Follow a tensor operation into the [CPU backend](crates/tf-core/src/backend/cpu.rs). |
| [tf-autograd](crates/tf-autograd/src/tape.rs) | Inspect how a tape records and applies [derivative rules](crates/tf-autograd/src/op.rs). |
| [tf-nn](crates/tf-nn/src/functional.rs) | Compile a functional graph and step through [training](crates/tf-nn/src/model.rs). |
| [tf-graph](crates/tf-graph/src/lib.rs) | Compare a static graph with eager execution. |
| [tf-rs](crates/tf-rs/src/lib.rs) | Use the Rust facade, [examples](crates/tf-rs/examples) and [integration tests](crates/tf-rs/tests). |
| [tf-python](crates/tf-python/python/tensorflow_rs) | Inspect the Python wrappers, type signatures and [native bindings](crates/tf-python/src/lib.rs). |

## Contribute

A small reproducible example of a wrong result is a useful contribution. Include the input
values, shapes, dtypes, expected result and the command you ran. For implementation work,
start with the [contributor guide](CONTRIBUTING.md) and [extension recipes](docs/02-how-to-extend.md).

The [architecture notes](ARCHITECTURE.md) and [milestone designs](docs/03-milestone-guides.md)
include proposals. The table above describes the implemented scope.

See [how to report security issues privately](SECURITY.md) before sharing sensitive details.
