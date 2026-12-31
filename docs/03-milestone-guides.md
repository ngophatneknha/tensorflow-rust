# 03 — Hướng dẫn Triển khai Chi tiết Milestone 3, 4 & 5

Tài liệu này là **cẩm nang thiết kế kỹ thuật (Engineering RFC)** giúp bạn tự triển khai tiếp từng hạng mục lớn của `tensorflow-rust` từ nền tảng Phase 1 + Milestone 2 hiện có. Mỗi mục đều có **thiết kế struct/trait cụ thể**, **thuật toán cốt lõi**, **cạm bẫy thường gặp** và **tiêu chí nghiệm thu (test checklist)**.

---

## 1. Milestone 3 — Modern Deep Learning & Data Pipeline

**Mục tiêu kiểm chứng cuối Milestone 3:** Train thành công **Mini-GPT (Character-level Transformer)** hoặc **ResNet-CNN** bằng Rust & Python, có async `tf.data` prefetch và xem được đồ thị loss trực tiếp trên **TensorBoard thật**.

> **Tiến độ** — Đã chạy ví dụ CNN có kết nối tắt trên Rust và Python với prefetch từ tensor trong RAM và log scalar TensorBoard. Xem [API đã triển khai và cách tái lập](05-functional-training.md). Các đoạn mã bên dưới là bản thiết kế ban đầu.

### 1.1. Functional Model API (`crates/tf-nn/src/functional.rs`)
`Sequential` chỉ biểu diễn được chuỗi thẳng `L1 -> L2 -> L3`. Để xây **ResNet** (`x + f(x)`), **U-Net**, **Transformer** (nhiều nhánh, nhiều input/output), ta xây dựng **Model Subclassing trait** + **Functional Graph Model**:

```rust
/// 1. Trait tổng quát cho mọi mô hình (giống `tf.keras.Model` subclassing)
pub trait Model: Send + Sync {
    fn forward(&self, inputs: &[TrackedTensor], training: bool) -> Result<Vec<TrackedTensor>>;
    fn trainable_variables(&self) -> Vec<Variable>;
    fn save_weights(&self, path: impl AsRef<Path>) -> Result<()>;
    fn load_weights(&self, path: impl AsRef<Path>) -> Result<()>;
}

/// 2. Functional DAG API (`let x = Input::new(...); let h = dense.apply(&x); ...`)
pub struct SymbolicNode {
    pub id: usize,
    pub shape: Shape,
}

pub enum FunctionalOp {
    Input { idx: usize },
    Layer(Arc<dyn Layer>),
    Add,        // Skip connection: x + f(x)
    Concat { axis: isize },
}
```

* **Cách chạy**: Lưu danh sách `nodes: Vec<(FunctionalOp, Vec<usize>)>` theo thứ tự topo. Khi gọi `forward`, duyệt `0..nodes.len()`, lưu kết quả trung gian vào `Vec<TrackedTensor>` và trả về các `output_ids`.
* **Test nghiệm thu**: Xây 1 Residual Block (`out = relu(dense2(relu(dense1(x))) + x)`), xác nhận gradient truyền qua cả nhánh shortcut lẫn nhánh chính khớp sai phân hữu hạn.

---

### 1.2. Các Layer Deep Learning hiện đại (`crates/tf-nn/src/layers.rs`)

#### A. `Embedding` (`[B, T]` chỉ số nguyên -> `[B, T, D]`)
* **Cần thêm Op vào `tf-core` & `tf-autograd`**:
  * Forward: `Tensor::gather_embedding(table: &Tensor, indices: &Tensor) -> Result<Tensor>` (đọc `indices` kiểu `I64`/`I32`/`F32`, copy từng hàng `table[idx]` sang output `[..., D]`).
  * Backward (`BackwardOp::EmbeddingGather`): khởi tạo `grad_table = zeros_like(table)`, với mỗi vị trí `(i, idx)` cộng dồn (**scatter-add**!) `grad_table[idx] += grad_out[i]`.
  * *Cạm bẫy*: **Phải cộng dồn (`+=`) chứ không ghi đè (`=`)** vì 1 token ID thường xuất hiện nhiều lần trong cùng một batch!

#### B. `MultiHeadAttention` (dùng trực tiếp `TrackedTensor::einsum` đã có ở Milestone 2!)
Nhờ `TrackedTensor::einsum` đã có sẵn VJP chuẩn trong Milestone 2, bạn viết Multi-Head Attention siêu gọn trong ~40 dòng Rust:
1. Chiếu tuyến tính `Q = x @ W_q`, `K = x @ W_k`, `V = x @ W_v` -> reshape `[B, T, H, D_h]` -> permute `[B, H, T, D_h]`.
2. Tính Attention Scores bằng `einsum`:
   ```rust
   let scale = 1.0 / (head_dim as f32).sqrt();
   let mut scores = TrackedTensor::einsum("bhqd,bhkd->bhqk", &[&q, &k])?.mul_scalar(scale)?;
   ```
3. Nếu là **Causal Self-Attention (GPT)**: cộng mask tam giác trên chứa `-1e9` (`scores = scores.add(&causal_mask)?`).
4. `attn_weights = scores.softmax(-1)?` -> (optional `Dropout`) -> `context = TrackedTensor::einsum("bhqk,bhkd->bhqd", &[&attn_weights, &v])?`.
5. Permute về `[B, T, H, D_h]` -> reshape `[B, T, H * D_h]` -> chiếu qua `W_o`.

#### C. `BatchNormalization` (Training vs Inference + EMA)
* Tham số: `gamma: Variable (trainable=true)`, `beta: Variable (trainable=true)`, `running_mean: Variable (trainable=false)`, `running_var: Variable (trainable=false)`, `momentum: f32` (mặc định `0.99`), `epsilon: f32` (`1e-3`).
* Khi `training == true`:
  * Với input 4D NHWC `[N, H, W, C]`, reduce theo axes `&[0, 1, 2]`; với 2D `[N, C]`, reduce theo `&[0]`.
  * Cập nhật EMA trên raw `Tensor` (không ghi vào tape): `running_mean = momentum * running_mean + (1 - momentum) * batch_mean`.
* Khi `training == false`: dùng `running_mean.value()` và `running_var.value()`.

#### D. `LSTM` & `GRU`
* Thực hiện `LSTMCell` gồm 4 cổng gộp chung 1 phép `matmul` lớn để tăng tốc CPU:
  `gates = x_t @ W_x + h_{t-1} @ W_h + b` (shape `[B, 4*H]`), sau đó cắt 4 phần `(i, f, g, o)` bằng slicing (`BackwardOp::Slice` và `SliceScatter` đã hỗ trợ lan truyền gradient qua phép cắt).
  * $i_t = \sigma(i)$, $f_t = \sigma(f)$, $g_t = \tanh(g)$, $o_t = \sigma(o)$
  * $c_t = f_t \odot c_{t-1} + i_t \odot g_t$
  * $h_t = o_t \odot \tanh(c_t)$

#### E. `Conv2DTranspose` & `DepthwiseConv2D`
* **Mẹo vàng**: `Conv2DTranspose` (deconvolution) có phép forward **chính là `conv2d_nhwc_backward_input`** đã viết sẵn trong `crates/tf-core/src/backend/cpu.rs`, còn backward theo input của nó chính là `conv2d_nhwc`!

---

### 1.3. `tf.data` Async Pipeline (`crates/tf-nn/src/data.rs`)

Nâng cấp `Dataset` từ in-memory lên **lazy streaming pipeline** giống `tf.data.Dataset`:

```rust
pub trait DataStream: Send {
    type Item: Send;
    fn next_item(&mut self) -> Option<Result<Self::Item>>;
}
```

Các combinator chuẩn:
1. **`MapParallel`**: dùng `rayon` hoặc pool thread xử lý song song `num_parallel_calls` phần tử.
2. **`ShuffleBuffer`**: duy trì buffer kích thước `buffer_size`, mỗi lần lấy ngẫu nhiên 1 phần tử ra và nạp phần tử tiếp theo từ upstream vào (không cần nạp toàn bộ dataset lên RAM!).
3. **`Batch` / `PaddedBatch`**: gom `batch_size` phần tử thành 1 tensor batch (hoặc pad về chiều dài lớn nhất trong batch).
4. **`Prefetch(buffer_size)`** — **Trái tim hiệu năng của `tf.data`**:
   ```rust
   let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Item>>(buffer_size);
   std::thread::spawn(move || {
       while let Some(item) = upstream.next_item() {
           if tx.send(item).is_err() { break; }
       }
   });
   ```
   Thread nền tự động đọc đĩa / augment / batch sẵn `buffer_size` mini-batch trong lúc thread chính đang chạy forward/backward!

---

### 1.4. Callbacks, LR Schedules, Metrics & Mixed Precision

* **Trait `Callback`** (`crates/tf-nn/src/callbacks.rs`):
  * Hooks: `on_train_begin`, `on_epoch_end(epoch, &EpochLogs) -> ControlFlow` (`Continue` / `StopTraining`).
  * Triển khai: `EarlyStopping(patience, min_delta)`, `ModelCheckpoint(path, save_best_only)`, `ReduceLROnPlateau(factor, patience)`, `CSVLogger`.
* **Trait `LrSchedule`**: `fn lr_at_step(&self, step: u64) -> f32` -> `CosineDecay`, `ExponentialDecay`, `WarmupCosineDecay`.
* **Gradient Clipping**: thêm helper `clip_by_global_norm(grads: &mut [Option<Tensor>], max_norm: f32)` cực kỳ quan trọng khi train LSTM & Transformer!
* **Mixed Precision**: giữ `master_weights: F32`, ép sang `F16`/`BF16` khi forward, nhân loss với `loss_scale` (ví dụ `1024.0`) trước `gradients()`, rồi chia gradient cho `loss_scale` và kiểm tra `NaN`/`Inf` (dynamic loss scaling) trước khi cập nhật `master_weights`.

---

### 1.5. TensorBoard `.tfevents` Writer (`crates/tf-nn/src/tensorboard.rs`)

Bạn có thể ghi file log mở được **trực tiếp bằng `tensorboard --logdir=./logs` thật** mà không cần phụ thuộc vào TensorFlow Python!

Cấu trúc nhị phân của một record trong file `events.out.tfevents.<timestamp>.<host>`:
1. **Lớp vỏ TFRecord** (lặp lại cho mỗi sự kiện):
   ```
   [u64 little-endian: data_len]
   [u32 little-endian: masked_crc32c(data_len_bytes)]
   [u8; data_len: protobuf-encoded Event]
   [u32 little-endian: masked_crc32c(data_bytes)]
   ```
   Trong đó `masked_crc32c(crc) = ((crc >> 15) | (crc << 17)).wrapping_add(0xa282ead8)`.
2. **Lớp Protobuf `Event`** (có thể tự encode ~30 dòng wire-format hoặc dùng crate `prost`):
   * `field 1 (double)`: `wall_time` (UNIX seconds)
   * `field 2 (int64)`: `step`
   * `field 5 (Summary)`: chứa `repeated Value { tag (string), simple_value (float) }`
* **Kiểm chứng**: chạy training -> ghi `logs/events.out.tfevents...` -> chạy `tensorboard --logdir=logs` và thấy ngay đường cong loss / accuracy!

---

## 2. Milestone 4 — GPU Acceleration & Graph Compiler (Mini-XLA)

### 2.1. GPU Backend đa nền tảng (`crates/tf-backend-wgpu`)

Sử dụng crate `wgpu` (chạy tự nhiên trên **Vulkan / Metal Apple Silicon / DX12 / WebGPU**):

```mermaid
flowchart LR
    T["Tensor (Device::Gpu(0))"] --> S["Storage::External(Arc<WgpuBuffer>)"]
    S --> B["WgpuBackend (impl Backend)"]
    B --> P["ComputePipeline Cache (HashMap<ShaderKey, wgpu::ComputePipeline>)"]
    P --> SH["WGSL Compute Shaders\n(elementwise, tiled matmul 16x16, reduce, conv2d)"]
```

* **Các nguyên tắc sống còn để GPU nhanh thật sự (không bị chậm hơn CPU)**:
  1. **Pipeline Caching**: Compile WGSL shader một lần duy nhất và cache trong `HashMap<ShaderKey, ComputePipeline>`.
  2. **Command Batching**: KHÔNG gọi `queue.submit()` + `device.poll(Wait)` sau từng op nhỏ! Gom nhiều compute pass vào 1 `CommandEncoder` và chỉ `submit` + đồng bộ khi đọc dữ liệu về CPU (`to_vec()`) hoặc chạm ngưỡng batch (ví dụ 64 dispatches).
  3. **Tiled MatMul trong WGSL**: Dùng `var<workgroup> tileA: array<f32, 256>;` (`16x16` shared memory tile) — tăng tốc gấp **10x–30x** so với shader matmul naive đọc global memory!
  4. **GPU Memory Pool**: Áp dụng chính thuật toán `BFCAllocator` của `tf-core` cho `wgpu::Buffer` (tái sử dụng GPU buffer theo power-of-2 size bin!).

### 2.2. Graph Compiler: `@tf.function` Tracing & Operator Fusion (`crates/tf-graph`)

Nâng cấp `tf-graph` từ đồ thị tĩnh đơn giản thành **compiler pipeline thu nhỏ (Mini-XLA)**:

1. **Symbolic Tracing (`@tf.function`)**:
   * Định nghĩa `SymbolicTensor { node_id: NodeId, shape: SymbolicShape, dtype: DType }` (với `SymbolicDim::{Known(usize), Dynamic}`).
   * Khi gọi hàm Python `@tf.function def step(x, w): ...`, Python tạo các `SymbolicTensor` làm đầu vào, chạy thân hàm 1 lần để ghi lại toàn bộ DAG vào `tf_graph::Graph`, rồi cache `ConcreteFunction` theo khóa `(input_shapes, input_dtypes)`.
   * Các lần gọi sau với cùng shape/dtype sẽ chạy thẳng **Compiled Graph trong Rust mà không chạy lại code Python**!
2. **Các pass tối ưu Grappler / XLA nên viết theo thứ tự**:
   * **Pass 1 — Constant Folding** *(đã có)*
   * **Pass 2 — Algebraic Simplification**: `x + 0 -> x`, `x * 1 -> x`, `x * 0 -> 0`, `transpose(transpose(x)) -> x`, `reshape(reshape(x, s1), s2) -> reshape(x, s2)`.
   * **Pass 3 — Common Subexpression Elimination (CSE)**: Hash `(OpKind, input_node_ids)` để gộp 2 node giống hệt nhau thành 1.
   * **Pass 4 — Operator Fusion (quan trọng nhất!)**:
     * Tìm các chuỗi op elementwise liên tiếp (`Add -> Mul -> Relu -> Sigmoid`) nơi mỗi node trung gian chỉ có `fan_out == 1`.
     * Gộp chúng thành một `OpKind::FusedElementwise(Vec<MicroOp>)`:
       * Trên **CPU**: sinh 1 vòng lặp duy nhất đọc RAM 1 lần, ghi RAM 1 lần (giảm 3x–5x băng thông RAM!).
       * Trên **wgpu**: tự động sinh chuỗi code **WGSL shader hợp nhất** tại runtime và compile qua pipeline cache -> đúng bản chất của XLA!
   * **Pass 5 — Static Reverse-Mode Differentiation**: thêm hàm `Graph::build_backward(loss_node, wrt_nodes) -> Graph` để tối ưu hóa chung cả đồ thị forward + backward!
   * **Pass 6 — Buffer Liveness & Memory Planning**: phân tích khoảng sống `[birth_step, last_use_step]` của từng node để tái sử dụng chung slot bộ nhớ cho các tensor trung gian không chồng lấp thời gian sống.

---

## 3. Milestone 5 — Ecosystem, Quantization & Distributed

### 3.1. `safetensors` Zero-Copy I/O (`crates/tf-core/src/safetensors.rs`)
Format `safetensors` cực kỳ đơn giản — viết thuần Rust dưới 150 dòng:
```
[u64 little-endian: header_size]
[UTF-8 JSON header: {"weight_name": {"dtype": "F32", "shape": [M, N], "data_offsets": [start, end]}, ...}]
[raw contiguous tensor bytes...]
```
* Hỗ trợ load trực tiếp trọng số mô hình từ HuggingFace (GPT-2, Llama, ResNet, BERT)!

### 3.2. ONNX Importer (`crates/tf-onnx`)
* Dùng `prost` biên dịch `onnx.proto` -> đọc `ModelProto` -> ánh xạ `NodeProto` (`Gemm`, `Conv`, `Relu`, `Add`, `BatchNormalization`, `MaxPool`, `Softmax`, `MatMul`, `LayerNormalization`) sang `tf_graph::Graph` (chú ý chuyển đổi layout **ONNX NCHW <-> TensorFlow NHWC** tự động ở biên Conv/Pool!).

### 3.3. Quantization (INT8 / INT4) & Edge WASM (`Mini-TFLite`)
* **Post-Training Quantization (PTQ)**: lượng tử hóa affine $q = \text{clamp}(\text{round}(x / s) + z, -128, 127)$ theo từng tensor hoặc từng channel (`per-channel` cho weights `Conv2D`/`Dense`).
* **Quantization-Aware Training (QAT)**: dùng ngay `TrackedTensor::custom_gradient` (đã có ở Milestone 2!) để cài đặt `FakeQuant` với Straight-Through Estimator (STE)!
* **WASM Target**: tắt `rayon` sau feature flag `parallel` trong `tf-core` để `cargo build -p tf-core --no-default-features --target wasm32-unknown-unknown` biên dịch thẳng chạy trên trình duyệt!

### 3.4. Distributed Training (`crates/tf-distribute`)
* Định nghĩa trait `Collective`:
  ```rust
  pub trait Collective: Send + Sync {
      fn world_size(&self) -> usize;
      fn rank(&self) -> usize;
      fn all_reduce_sum(&self, tensor: &Tensor) -> Result<Tensor>;
      fn broadcast(&self, tensor: &Tensor, root_rank: usize) -> Result<Tensor>;
  }
  ```
* **Single-node (`MirroredStrategy`)**: chạy `N` thread độc lập (mỗi thread giữ bản sao `Model` + batch riêng), cuối bước backward đồng bộ `all_reduce_sum` qua `Arc<Barrier>` rồi chia cho `N` trước khi gọi `optimizer.apply_gradients`.
* **Multi-node (`MultiWorkerMirroredStrategy`)**: triển khai thuật toán **Ring-AllReduce** (Scatter-Reduce + AllGather, tổng băng thông $2\frac{N-1}{N} \cdot S$ không phụ thuộc số lượng node $N$!) qua TCP/gRPC.
