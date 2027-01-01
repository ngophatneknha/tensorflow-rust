# tensorflow-rust

**Train a random forest or a neural network in Rust, from the same dataset, on your CPU.**

`tf-rs` is an independent, experimental Rust library for tabular machine learning,
language modeling, tensors and automatic differentiation. Training, prediction and evaluation run in
Rust. The default build needs a stable Rust toolchain and a native linker.
Python, TensorFlow and scikit-learn are optional tools for interoperability or comparison.

[Hướng dẫn tiếng Việt](docs/README.md) · [Dữ liệu bảng và CSV](docs/07-tabular.md) · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

## Try a prebuilt executable

Open a trusted, successful [CI run](https://github.com/ngophatneknha/tensorflow-rust/actions/workflows/ci.yml)
and download the `tf-tabular` artifact for your OS and CPU. Extract the ZIP,
then extract `tf-tabular.tar.gz`. In a terminal in that directory, run
`./tf-tabular` on Linux or macOS, or `.\tf-tabular.exe` in PowerShell.
The executable includes [Iris](crates/tf-ml/data/NOTICE.md) and works offline.
CI artifacts expire after 14 days. The source build below works independently.

## Get the source

```sh
git clone https://github.com/ngophatneknha/tensorflow-rust.git
cd tensorflow-rust
```

For a pull request, check out its branch before running the commands below.
Use this checkout for the Rust examples and the optional Python extension.

## Train and evaluate in Rust

```sh
cargo run --locked -p tf-rs --bin tf-tabular
cargo run --locked -p tf-rs --bin tf-tabular -- --model mlp
cargo test --locked --workspace
```

The first command trains a random forest. The second uses the Rust neural
network engine. Both hold out 30 of 150 Iris rows with ten samples per species
and report accuracy, macro F1 and a confusion matrix. Add `--help` after
`--` to see model choices and the format for your own CSV file.

## Save a classifier and predict on new rows

The prebuilt archive includes `features.csv`. With the source checkout, create
that file with a single line `5.1,3.5,1.4,0.2`. Run these commands in a directory
where `iris.json` does not exist yet.

```sh
./tf-tabular --model logistic --pca 2 --save iris.json
./tf-tabular --load iris.json --csv features.csv
```

The second command prints `Iris-setosa`. The file stores the training split's
scaler, PCA axes, classifier and label names. For your own data, omit the target
at prediction time and keep feature names and order unchanged.
See [model formats and validation in Vietnamese](docs/08-stage2.md).

## Tune a pipeline without touching the holdout

```sh
cargo run --locked -p tf-ml --example pipeline_search
cargo run --locked -p tf-rs --bin tf-tabular -- --model logistic --degree 2 --grid 0.1,1,10 --folds 5
```

The example searches over polynomial degree and L2. The CLI fixes the
degree and compares three L2 values. Both reserve 30 Iris rows up front,
fit preprocessing inside each fold, then refit the winner on the other
120 rows. Use `--trials 2` to sample two candidates without replacement.
See the [Vietnamese pipeline guide](docs/09-pipelines.md) for missing
values, one-hot encoding, model selection and a runnable CSV example.

## Use the Rust API

To reuse a fitted classifier in a Rust application, add
`tf-rs = { path = "../tensorflow-rust/crates/tf-rs" }` under `[dependencies]`
in a neighboring project's `Cargo.toml`.

```rust
use tf_rs::ml::{datasets::load_iris, metrics::accuracy_score, RandomForestClassifier};

fn main() -> tf_rs::Result<()> {
    let (train, test) = load_iris()?.stratified_split(0.2, 42)?;
    let model = RandomForestClassifier::fit(
        train.features(), train.targets(), Default::default(),
    )?;
    let predictions = model.predict(test.features())?;
    println!("Held-out accuracy {:.3}", accuracy_score(test.targets(), &predictions)?);
    Ok(())
}
```

Use `cargo doc --locked --no-deps --open -p tf-ml` for the tabular API.
The included [Iris data](https://doi.org/10.24432/C56C76) is by R. A. Fisher
and distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Train a sequence model on CPU

```sh
cargo run --release --locked -p tf-rs --bin tf-sequence -- --model transformer --save mean.json
cargo run --release --locked -p tf-rs --bin tf-sequence -- --model transformer --load mean.json --values 0.2,0.5,-0.1,0.4
```

The first command learns the arithmetic mean of four numbers from synthetic
examples, selects an epoch on validation data and reports test MSE. The second
uses the saved weights. Choose a new path for each training run. Other models
are `lstm`, `gru`, `attention` and `encoder`. Native CI also provides a
`tf-sequence` archive with the executable and the [Vietnamese guide](docs/10-sequences.md).

The Rust API accepts batch-first float32 embeddings. It supports stateful
chunking via explicit recurrent states, boolean visibility masks, causal
self-attention, encoder memory reuse and trainable encoder-decoder stacks.
The executable is a numerical demonstration. It ships without a tokenizer
or pretrained language weights.

## Train a small language model and generate text

```sh
cargo run --release --locked -p tf-rs --bin tf-text -- --save garden.json --eval crates/tf-rs/data/text-eval.txt
cargo run --release --locked -p tf-rs --bin tf-text -- --load garden.json --prompt "Sáng nay"
cargo run --release --locked -p tf-rs --bin tf-text -- --resume garden.json --demo --steps 5 --save next.json
```

This example learns six Vietnamese sentences from scratch with a byte-level
BPE tokenizer and a 14,448-parameter causal Transformer. The default completion
is `Sáng nay trời xanh và gió nhẹ.` The example demonstrates memorization.
The three evaluation sentences recombine familiar words. For your own UTF-8
corpus use `--train FILE` with one document per line, including when resuming.

Each native CI job publishes a `tf-text` archive with a trained `demo.json`,
evaluation text, executable and [Vietnamese guide](docs/11-language.md).
Use `--help` for sampling controls. All steps run locally on CPU.

## Accelerate matrix products and attention

```sh
cargo build --release --locked -p tf-rs --features wgpu --bins
./target/release/tf-accelerate --list
./target/release/tf-accelerate --size 512 --runs 9
./target/release/tf-accelerate --size 512 --runs 9 --gpu 0
./target/release/tf-text --device gpu:0 --load garden.json --prompt "Sáng nay"
```

Choose an adapter index from the list. Without the optional feature, the
CPU still uses runtime SIMD and supports tiled attention via `tf-text --device cpu`.
The default `dense` path supports higher derivatives. The accelerated decoder
uses f32 matrix products and tiled online softmax in the forward pass.
WGPU executes embedded WGSL kernels via native graphics drivers. Tensors,
backward passes and optimizer state stay on the CPU. Transfers and readback
are included in timings, so small inputs can be faster on CPU.

CI publishes `tf-accelerate` bundles with the native executables and a trained
`demo.json`. See the [Vietnamese acceleration guide](docs/12-acceleration.md)
for supported shapes, device selection and numerical tests.

## Train with GPU-resident tensors

```sh
cargo build --release --locked -p tf-rs --features wgpu --bin tf-accelerate --bin tf-train-gpu
./target/release/tf-accelerate --list
./target/release/tf-train-gpu --gpu 0 --optimizer adamw --steps 100
./target/release/tf-train-gpu --gpu 0 --optimizer sgd --steps 100 --unfused
```

The GPU training example fits a two-layer network on a deterministic
regression problem. `GpuSession` queues compute, `GpuTensor` holds f32
device buffers, `GpuTape` differentiates recorded operations and
`GpuOptimizer` updates GPU weights and slots. The example reports tensor
transfers, dispatches and held-out error. Small kernel descriptors are
counted separately. The fused dense path combines matrix multiplication,
bias and optional ReLU. Attention backward recomputes probabilities on GPU.

This API is opt-in. Existing `Tensor`, `GradientTape` and `tf-text` keep
their host-backed behavior. See the [GPU training guide](docs/13-gpu-training.md)
for a Rust example, capabilities and limitations.

## Train and resume a GPU Transformer

```sh
cargo build --release --locked -p tf-rs --features wgpu --bin tf-train-transformer
./target/release/tf-train-transformer --gpu 0 --precision fp16 --steps 30 --save first.json
./target/release/tf-train-transformer --gpu 0 --resume first.json --demo --steps 30 --prompt "Sáng nay"
```

`GpuLanguageTrainer` keeps the decoder forward pass, gradients and optimizer
on one WGPU device. Choose `f32`, `fp16` or `bf16` for projection operands.
These two packed formats use f32 arithmetic. A bounded buffer pool recycles
temporary storage. Checkpoints include BPE merges, weights, step and optimizer
slots. Rust handles tokenization and file I/O on CPU. The GPU handles generation.
See the [GPU Transformer guide](docs/14-gpu-transformer.md) for custom text,
memory accounting, checkpoint validation and numerical tests.

## Generate text with a GPU KV cache

```sh
cargo build --release --locked -p tf-rs --features wgpu --bins
./target/release/tf-accelerate --list
./target/release/tf-train-transformer --precision f32 --checkpoint-blocks --steps 30 --save gpu.json
./target/release/tf-generate-gpu --load gpu.json --prompt "Sáng nay" --quantize int4
./target/release/tf-generate-gpu --load gpu.json --prompt "Mùa" --temperature 0.8 --top-k 16 --top-p 0.9
```

Use `--precision native-fp16` on adapters that list `shader_f16=true` to
multiply projection operands in shader f16 and accumulate in f32. Training
can recompute block activations in backward with `--checkpoint-blocks`.
Generation uses per-layer GPU KV buffers, greedy or seeded sampling, a
UTF-8 filter and one final readback. Use `--quantize int8` or `int4` for
weight-only inference. See the [Vietnamese guide](docs/15-gpu-inference.md)
for precision choices, cache ownership and limitations.

## Try the residual CNN

Run this command from the repository root.

```sh
cargo run --locked -p tf-rs --example residual_cnn
```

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

## Optional Python bindings

The `tensorflow_rs` package exposes the tensor, autodiff and neural network
APIs. The tabular estimators and the command-line tool are Rust APIs.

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
| Tabular ML | Logistic regression, linear and RBF SVM, gradient and histogram boosting, AdaBoost, trees, forests, Extra Trees, k-NN, Gaussian naive Bayes, linear and ridge regression | Dense numeric rows in memory. Supervised CLI runs reserve a separate holdout. |
| Feature pipelines | Imputation, numeric one-hot encoding, polynomial features, scaling, PCA, stratified folds, grid and randomized search, JSON snapshots | Missing values require explicit imputation. Snapshots up to 128 MiB. |
| Clustering | k-means, DBSCAN, agglomerative linkage and diagonal Gaussian mixtures | Rust API. Dense linkage is for small datasets. |
| GPU inference | Native f16 projections, KV caching, sampling, INT8 and INT4 weights | One request per cache. GPU sampling supports vocabularies up to 1,024 tokens. |
| GPU Transformer | Causal decoder training, memory pool, mixed storage and resumable checkpoints | One WGPU device, optional activation recomputation, 128 MiB checkpoint limit. |
| Resident GPU training | Explicit f32 storage, first-order GPU tape, fused dense, attention gradients, SGD and AdamW | Requires the wgpu feature and a supported adapter. |
| Acceleration | SIMD, blocked MatMul, Flash Attention and optional WGPU | Host-backed f32 forward kernels. GPU attention head width up to 128. First-order CPU backward for flash. |
| Tensors | Strided views, broadcasting, slicing, masking, batched matrix multiplication, einsum, eight storage dtypes | CPU by default. Use float32 for training. Several kernels, including matmul and reductions, compute internally in float32. |
| Differentiation | Reverse-mode tapes, nested derivatives, Jacobians, custom VJPs in Rust, forward-mode dual tensors | Higher derivatives depend on the operation. Cast and boolean masking detach gradients. Convolution and max-pool backward kernels support first derivatives. |
| Models | Sequential and functional graphs, shared layers, multi-input/output, Dense, Conv2D, pooling, dropout, normalization | A shared loss function is summed across outputs. Python creates a fresh optimizer for each fit call. |
| Text | Byte BPE, WordPiece with a supplied vocabulary, tied embeddings, causal Transformer, KV cache, sampling, AdamW resume | f32, right padding, 64 input tokens in the CLI demo. |
| Sequences | LSTM, reset-after GRU, multi-head attention, Transformer encoder and encoder-decoder | Rust API, dense f32 inputs, quadratic attention memory. |
| Training | SGD, Adam, AdamW, RMSprop, warmup and cosine decay, validation early stopping, bounded prefetch, TensorBoard | JSON checkpoints save model weights and BatchNorm moving statistics. Recreate the same architecture and optimizer separately. |
| Graphs | Rust DAG executor, constant folding and reachability pruning | No automatic tracing, GPU backend, SavedModel import or TensorFlow checkpoint interchange. |

This is a subset of the TensorFlow-style API. Public interfaces and file formats may change before 1.0.
See the [numerical and compatibility notes](docs/06-quality.md) for validated cases.

## Explore the implementation

| Crate | Start here |
|---|---|
| [tf-ml](crates/tf-ml/src/lib.rs) | Follow [data splitting](crates/tf-ml/src/model_selection.rs), [tree fitting](crates/tf-ml/src/tree.rs) and [reference tests](crates/tf-ml/tests/reference.rs). |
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
