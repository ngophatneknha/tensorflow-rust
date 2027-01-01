# Changelog

## Unreleased · 0.1 preview

### Native Rust

- Add explicit GPU storage, command batching and transfer counters. Record
  first-order reverse mode on device buffers for dense networks and attention.
- Fuse matrix multiplication, bias and optional ReLU, as well as each
  parameter's optimizer update. Include momentum SGD, AdamW and a
  `tf-train-gpu` regression example in the accelerated CI archive.

- Dispatch CPU f32 matrix multiplication to safe SIMD microkernels, with
  packed right-hand panels for large products and scalar tail handling.
- Add optional WGPU matrix products and tiled attention, first-order
  attention gradients, decoder device selection and the `tf-accelerate`
  tool for device discovery, numerical checks and end-to-end timings.

- Add byte-level BPE, vocabulary-based WordPiece, differentiable embeddings
  and a decoder-only Transformer with tied output weights, RoPE, RMSNorm and SwiGLU.
- Train on right-padded token batches with accumulated, globally clipped gradients.
  Resume AdamW from a versioned checkpoint and generate UTF-8 text with a KV
  cache, temperature, top-k and nucleus sampling using `tf-text`.

- Compose fitted feature pipelines with imputation, one-hot encoding,
  polynomials, scaling and PCA. Persist the transforms with the estimator.
- Add stratified folds and reproducible grid and randomized search. The CLI
  keeps its outer holdout separate from parameter selection.
- Add AdaBoost, Extra Trees, histogram boosting, DBSCAN, agglomerative
  clustering, diagonal Gaussian mixtures, ROC and PR areas, log loss and
  silhouette scores. Include Rust examples for tuning and timing scaling.

- Train and evaluate tabular models using `tf_rs::ml` or the offline
  `tf-tabular` executable. Use the bundled Iris data or a numeric CSV.
- Fit binary and multinomial logistic regression, linear and RBF SVM,
  PCA, and gradient boosting for regression or classification.
- Save fitted models with `ModelFile`. Use `tf-tabular --save` and `--load` to
  keep preprocessing, CSV feature order and label names with the estimator.
- Cargo's default workspace build and test suite work without Python.
  For direct work on the optional PyO3 crate, enable the `bindings` feature.
  The Python package build selects `extension-module` automatically.

### Training and differentiation

- Train LSTM, reset-after GRU, masked multi-head attention and pre-norm
  Transformers on batch-first Rust tensors. Add the offline `tf-sequence` demo.
- Add channel-last BatchNorm, residual convolution blocks, global average
  pooling, AdamW, warmup and cosine decay, and early stopping that restores
  the best model state. Save running statistics alongside trainable parameters.

- Build graphs with shared layers, branches and several inputs and outputs in Rust
  and Python. Gradients accumulate through slices and repeated concatenation inputs.
- Train the [residual CNN](docs/05-functional-training.md) with optional batch
  prefetch and TensorBoard scalar logs. The data is generated locally.
- Fix shared-variable updates, binary accuracy, gradients for extreme logits,
  and reuse of non-persistent gradient tapes.

### Changes to existing calls

- MSE and binary cross-entropy align `[N]` and `[N, 1]` per sample. Other mismatched
  target shapes fail early. Use `bce_logits` when the model returns logits.
- Python `item()` and `to_list()` return native integers and booleans for those
  dtypes. Two integer tensors use checked elementwise arithmetic. Division
  truncates toward zero. Overflow and division by zero return errors.
  Mixed integer widths produce int64. Floating point equality is exact.
- Version 1 JSON weights require matching shapes, dtypes and names in model order.
  Recreate the same layer names before loading. Automatically numbered variables
  match by position. Saving rejects non-finite weights and replaces the previous
  file only after the new file has been written and synced.

### Distribution

- Install the Python extension from source on CPython 3.9–3.13 with a Rust toolchain.
  Wheels include type signatures and the Apache-2.0 license.
- See [verification notes](docs/06-quality.md) for reference checks and limits.
