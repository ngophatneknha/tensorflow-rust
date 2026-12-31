# 01 — Hướng dẫn đọc hiểu toàn bộ Codebase

Tài liệu này đi sâu vào từng crate, cấu trúc dữ liệu, bất biến (invariants) và luồng thực thi thực tế của `tensorflow-rust` ở Phase 1 và Milestone 2. Xem thêm [Functional API và vòng huấn luyện mới](05-functional-training.md).

---

## 1. Sơ đồ phụ thuộc giữa các crate

```mermaid
flowchart BT
    CORE["tf-core\n(Tensor, Shape, DType, BFCAllocator, Backend, CpuBackend, Slicing, Einsum)"]
    AUTO["tf-autograd\n(GradientTape, Higher-Order VJP, Variable, DualTensor JVP)"]
    GRAPH["tf-graph\n(Static DAG IR, Constant Folding, DCE, Executor)"]
    NN["tf-nn\n(Layers, Initializers, Activations, Losses, Optimizers, Dataset, Sequential)"]
    ML["tf-ml · dữ liệu bảng, mô hình và đánh giá"]
    RS["tf-rs · API Rust, ví dụ và tf-tabular"]
    PY["tf-python\n(PyO3 Extension _tensorflow_rs + Python Package tensorflow_rs)"]

    RS --> ML
    ML --> CORE
    AUTO --> CORE
    GRAPH --> CORE
    NN --> AUTO
    NN --> CORE
    RS --> CORE
    RS --> AUTO
    RS --> NN
    RS --> GRAPH
    PY --> CORE
    PY --> AUTO
    PY --> NN
```

**Nguyên tắc phân tầng bất di bất dịch:**
1. **`tf-core` KHÔNG biết gì về `GradientTape` hay Neural Network.** Nó chỉ xử lý toán học Tensor thuần túy, bộ nhớ và hardware kernels.
2. **`tf-autograd` KHÔNG chứa logic Layer/Optimizer.** Nó chỉ bọc `Tensor` thành `TrackedTensor` để ghi đồ thị đạo hàm động và định nghĩa `Variable`.
3. **`tf-nn`** dùng API của `tf-core` và `tf-autograd` để huấn luyện trên CPU.
4. **`tf-python` là lớp FFI mỏng (thin binding)** chuyển đổi kiểu dữ liệu Python <-> Rust và giải phóng GIL khi chạy các phép tính nặng.
5. **`tf-ml`** dùng bộ sinh số ngẫu nhiên và tensor của `tf-core`. API `tf_rs::ml` và chương trình `tf-tabular` hoạt động độc lập với Python. Xem [hướng dẫn dữ liệu bảng](07-tabular.md).

---

## 2. Giải phẫu chi tiết từng Crate

### 2.1. `crates/tf-core` — Lõi Tensor & Tính toán

| File | Vai trò & các kiểu dữ liệu chính |
|---|---|
| `src/dtype.rs` | Enum `DType` gồm 8 kiểu (`F16`, `BF16`, `F32`, `F64`, `I32`, `I64`, `U8`, `Bool`) + bộ chuyển đổi bit thuần Rust không phụ thuộc ngoài (`f32_to_f16`, `f16_to_f32`, `f32_to_bf16`, `bf16_to_f32`). |
| `src/device.rs` | Enum `Device::{Cpu, Gpu(usize)}` hiển thị theo chuẩn TensorFlow (`/CPU:0`, `/GPU:0`). |
| `src/error.rs` | `TfError` (dùng `thiserror`) và `Result<T>` thống nhất cho toàn workspace. |
| `src/rng.rs` | PRNG thuần Rust `Rng` (`SplitMix64` + `Xoshiro256++`) + phân phối chuẩn Box-Muller + Fisher-Yates shuffle + `set_global_seed`. |
| `src/shape.rs` | Struct `Shape`: tính C-contiguous strides, kiểm tra contiguous, suy luận `reshape` có `-1`, broadcasting chuẩn NumPy (`broadcast_with`, `broadcast_strides`), chuẩn hóa trục âm (`normalize_axis`). |
| `src/allocator.rs` | **`BFCAllocator`** (Best-Fit with Coalescing) chia 17 bin theo lũy thừa của 2 từ `256` đến `16M` phần tử `f32` (cap cache 256 MB) + **`PooledF32`** (RAII tự trả vùng nhớ về bin khi `Drop`, hỗ trợ `Clone` lấy vùng nhớ từ pool). |
| `src/backend/mod.rs` | `CpuBuffer` (enum 8 kiểu dữ liệu, trong đó `F32(Arc<PooledF32>)`), `Storage` (có `make_mut_f32` hỗ trợ **Copy-on-Write** qua `Arc::make_mut`, `cast`, `gather_indices`), `TensorView<'a>`, trait **`Backend`** và dispatcher `backend_for(Device)`. |
| `src/backend/cpu.rs` | **`CpuBackend`** thuần Rust: fast-path cho contiguous & scalar broadcast, ngưỡng đa luồng `PAR_THRESHOLD = 16_384` với `rayon`, `matmul` theo thứ tự vòng lặp cache-friendly `i-k-j` chia block `64`, reductions, và **NHWC `conv2d` / `max_pool2d`** (`VALID`/`SAME`) kèm backward kernels. |
| `src/tensor.rs` | Struct **`Tensor`** (gồm `storage`, `shape`, `strides`, `offset`, `dtype`, `device`), toàn bộ constructors, zero-copy views, Multi-DType dispatch (đường tính riêng cho một số phép toán `F64` và số nguyên, ưu tiên `F32` khi huấn luyện), COW in-place ops (`relu_inplace`, `sub_inplace`, ...), operator overloading (`+`, `-`, `*`, `/`). |
| `src/indexing.rs` | `SliceArg` (`Full`, `Index`, `Range`, `NewAxis`, `Ellipsis`), `Tensor::slice` (hỗ trợ bước nhảy âm `::-1` trên mọi DType) và `Tensor::boolean_mask`. |
| `src/einsum.rs` | Parser `parse_einsum` (hỗ trợ explicit `->`, implicit, và `...` ellipsis) + nhánh tối ưu `try_fast_binary_matmul` biến contraction 2 toán hạng (như `bhqd,bhkd->bhqk`) thành `permute -> reshape -> matmul -> reshape`, cùng nhánh tổng quát `general_einsum` cho N toán hạng bất kỳ (trace, diagonal, bilinear...). |

#### Cách hoạt động của Strided Views & Copy-on-Write (COW)
* Một `Tensor` **không sở hữu trực tiếp `Vec`**, mà giữ `Storage` bọc `Arc<PooledF32>` (hoặc `Arc<Vec<T>>`) kèm `(shape, strides, offset)`.
* Khi gọi `transpose()`, `permute()`, `expand_dims()`, `squeeze()`, `broadcast_to()`, `slice_rows()`:
  * **Không có byte dữ liệu nào bị sao chép** — chỉ metadata `shape`/`strides`/`offset` thay đổi và `Arc::clone` tăng refcount lên 1.
  * Khi `broadcast_to` kéo giãn một chiều từ `1` sang `N`, stride của chiều đó được đặt bằng `0`.
* Khi gọi phép in-place (như `var.assign_sub(&delta)` -> `sub_inplace`):
  * Nếu `Arc::strong_count == 1` (không ai khác đang dùng chung buffer), `Arc::make_mut` trả về `&mut [f32]` ngay lập tức -> **0 lần cấp phát bộ nhớ**.
  * Nếu `Arc::strong_count > 1` (ví dụ một `GradientTape` đang giữ bản sao cũ để tính backward), `Arc::make_mut` tự động gọi `PooledF32::clone()` (lấy buffer từ `BFCAllocator`) -> **an toàn tuyệt đối, không làm hỏng dữ liệu của tape**.

---

### 2.2. `crates/tf-autograd` — Động cơ Vi phân Tự động (Reverse & Forward)

| File | Vai trò & các kiểu dữ liệu chính |
|---|---|
| `src/op.rs` | `TensorId(u64)`, `CustomVjpFn`, và enum **`BackwardOp`** định nghĩa quy tắc VJP (Vector-Jacobian Product) cho ~30 phép toán. |
| `src/tape.rs` | **`GradientTape`** quản lý stack các tape đang hoạt động trong `thread_local! { static ACTIVE_TAPES }`. Hỗ trợ `new()`, `persistent()`, `watch()`, `stop_recording()`, `gradients()`, `gradients_tracked()` (higher-order), và `jacobian()`. |
| `src/variable.rs` | **`TrackedTensor`** (gắn `TensorId` vào `Tensor`, mọi op tự gọi `record_op`) và **`Variable`** (`Arc<RwLock<Tensor>>` giữ cố định 1 `TensorId` duy nhất suốt vòng đời; mỗi lần gọi `.read()` sẽ tự đăng ký `id` vào tất cả tape đang active nếu `trainable == true`). |
| `src/forward.rs` | **`DualTensor { primal, tangent }`** và **`forward_jvp`** cho Forward-mode AD (tính đồng thời $f(x)$ và $J_f(x) \cdot v$ trong 1 lượt forward). |

#### Bí quyết thiết kế Higher-Order `GradientTape` (Đạo hàm bậc 2, bậc 3, ...)
Hãy nhìn cách `tape2` lồng `tape1` hoạt động trong `src/tape.rs` và `src/op.rs`:

1. **Mọi toán hạng lưu trong `BackwardOp` đều là `TrackedTensor` (giữ nguyên `TensorId` gốc)** thay vì `Tensor` thô.
2. Với các op mà đạo hàm phụ thuộc vào chính output (như `exp(x)`, `tanh(x)`, `sigmoid(x)`, `softmax(x)`), `TrackedTensor::from_op_with_self` tạo `TrackedTensor` output trước để truyền vào `BackwardOp`. Nhờ vậy output node có mặt trên **cả inner tape lẫn outer tape**.
3. Khi `tape1.gradients_tracked(...)` chạy backward:
   * Nó **chỉ tạm dừng ghi (`recording = false`) trên chính `tape1`** và **nhả `RefCell` borrow** trước khi chạy vòng lặp backward (bằng cách snapshot `entries`).
   * Mọi phép tính trong `op.backward_tracked(&grad_out)` đều gọi các hàm của `TrackedTensor` (`grad_out.mul(&rhs)`, `grad_out.unbroadcast_to(...)`).
   * Do `tape2` vẫn đang bật trên `ACTIVE_TAPES` và đang watch `x.id()`, **toàn bộ quá trình lan truyền ngược của `tape1` tự động được ghi lại như các phép toán thuận trên `tape2`**!
   * Khi gọi `tape2.gradient(&dy_dx, x)`, ta nhận ngay đạo hàm bậc 2 $\frac{d^2 y}{dx^2}$ (và có thể lồng tiếp `tape3`, `tape4`... bất kỳ bậc nào).
4. **Chi phí khi chỉ dùng bậc 1**: Khi không có outer tape nào đang mở, `record_op` chỉ kiểm tra `tapes.is_empty()` và return ngay -> gần như **zero overhead**.

---

### 2.3. `crates/tf-nn` — API cấp cao kiểu `tf.keras`

| File | Vai trò |
|---|---|
| `src/initializers.rs` | `Initializer`: `Zeros`, `Ones`, `Constant`, `RandomNormal`, `RandomUniform`, `GlorotUniform` (Xavier), `HeNormal` (Kaiming). |
| `src/activations.rs` | `Activation`: `Linear`, `Relu`, `LeakyRelu`, `Sigmoid`, `Tanh`, `Softmax`, `Gelu`. |
| `src/layers.rs` | Trait `Layer` + 7 lớp: `Dense`, `Conv2D` (NHWC), `MaxPool2D`, `Flatten`, `Dropout` (inverted dropout), `LayerNorm`, `ActivationLayer`. |
| `src/losses.rs` | Trait `Loss` + 4 hàm loss: `MeanSquaredError`, `BinaryCrossentropy`, `CategoricalCrossentropy`, `SparseCategoricalCrossentropy` (dùng `log_softmax` ổn định số học). |
| `src/optimizers.rs` | Trait `Optimizer` + `SGD` (hỗ trợ momentum & weight decay), `Adam` (bias correction + decoupled AdamW weight decay), `RMSprop`. Trạng thái (`m`, `v`, velocity) được lưu trong `HashMap<TensorId, Tensor>` gắn theo `var.id()`. |
| `src/data.rs` | `Dataset::from_tensor_slices` hỗ trợ `.batch(n)` và `.shuffle(bool)`. |
| `src/model.rs` | `Sequential`: `forward`, `predict`, `summary`, `train_step`, `fit`, `evaluate_loss`, `evaluate_accuracy`, và checkpoint JSON `save_weights`/`load_weights`. |

---

### 2.4. `crates/tf-graph` — Nền tảng Static Computational Graph (`tf.Graph`)

* Chứa trong `src/lib.rs`:
  * `Graph` lưu danh sách `Node` theo thứ tự append (bất biến quan trọng: **chỉ số `NodeId` tăng dần luôn là một thứ tự topo hợp lệ**, không cần chạy Kahn's sort mỗi lần chạy!).
  * `fold_constants()`: quét tuyến tính từ `0..len`, nếu mọi input của một node đều là `OpKind::Const`, tính trước giá trị và thay thế node đó thành `OpKind::Const`.
  * `reachable_from(targets)`: duyệt ngược DFS từ `targets` để tìm tập node sống (`live`), bỏ qua toàn bộ nhánh chết (**Dead Code Elimination**) khi gọi `graph.run(targets, feeds)`.

---

### 2.5. `crates/tf-rs` & `crates/tf-python`

* **`tf-rs`** (`crates/tf-rs/src/lib.rs`): crate mặt tiền (facade) tái xuất toàn bộ 4 crate trên theo namespace giống TensorFlow (`tf_rs::{Tensor, Variable, GradientTape, keras, graph, autodiff, random}`). Đây là nơi chứa toàn bộ integration tests (`tests/integration_tests.rs`) và 3 ví dụ chạy độc lập (`examples/*.rs`).
* **`tf-python`**:
  * `src/lib.rs`: PyO3 bindings cho `PyTensor`, `PyVariable`, `PyGradientTape` (đánh dấu `#[pyclass(unsendable)]` vì giữ `Rc<RefCell>`), `PyDualTensor`, `PySequential`.
  * Hỗ trợ đọc trực tiếp **PEP-3118 Buffer Protocol** (`try_extract_from_buffer`) từ `NumPy ndarray`, `array.array`, `memoryview` mà không cần ép sang Python list.
  * Giải phóng Python GIL (`py.allow_threads(...)`) khi chạy `Sequential::fit` và `Sequential::predict` để đa luồng Rust (`rayon`) chạy tối đa công suất mà không khóa Python.
  * `python/tensorflow_rs/__init__.py`: lớp vỏ Python gọn gàng tạo namespace `tf.keras.layers.*`, `tf.nn.*`, `tf.autodiff.*`, `tf.random.*`.

---

## 3. Luồng sống của 1 bước Training (`Sequential::train_step`)

```mermaid
sequenceDiagram
    participant User as Model::train_step
    participant Tape as GradientTape (TLS)
    participant Layer as Dense Layer
    participant Core as tf-core (CpuBackend + BFC)
    participant Opt as Adam Optimizer

    User->>Tape: GradientTape::new() (push vào ACTIVE_TAPES)
    User->>Layer: forward(&x, training=true)
    Layer->>Tape: kernel.read() -> tự watch kernel.id()
    Layer->>Core: x.matmul(&kernel) -> cấp phát buffer từ BFCAllocator
    Layer->>Tape: record_op(out_id, BackwardOp::MatMul { lhs, rhs })
    User->>Core: loss_fn.compute(y_true, preds)
    User->>Tape: tape.gradients_for_vars(&loss, &vars)
    Tape->>Core: Duyệt entries ngược -> gọi backward_tracked()
    Tape-->>User: Trả về Vec<Option<Tensor>> (grads)
    User->>Tape: drop(tape) -> gỡ khỏi ACTIVE_TAPES, giải phóng buffer trung gian về BFCAllocator
    User->>Opt: apply_gradients(&grads_and_vars)
    Opt->>Core: var.assign_sub(&update) -> COW sub_inplace (0 cấp phát nếu ref_count == 1)
```

---

## 4. Các bất biến (Invariants) cần giữ khi sửa code

1. **Thứ tự trục ảnh luôn là NHWC** (`[Batch, Height, Width, Channels]`) và kernel Conv2D luôn là **HWIO** (`[K_h, K_w, C_in, C_out]`) giống TensorFlow Python.
2. **Không bao giờ giữ `RefCell::borrow_mut()` trên `TapeState` khi đang gọi `op.backward_tracked(...)`** — vì `backward_tracked` sẽ gọi lại `record_op` (lặp qua `ACTIVE_TAPES`) và sẽ gây panic `BorrowMutError` nếu còn giữ borrow! Luôn snapshot dữ liệu rồi nhả borrow trước như hiện tại trong `crates/tf-autograd/src/tape.rs`.
3. **Mọi phép toán trong `tf-autograd` phải un-broadcast gradient về đúng shape ban đầu** (`grad.unbroadcast_to(orig_shape)`), nếu không sẽ sai shape mỗi khi cộng bias `[C]` vào `[N, C]` hoặc nhân scalar!
4. **`Variable` phải giữ nguyên `TensorId` khi `assign` / `assign_sub` / `assign_add`** — vì `Adam`/`SGD`/`RMSprop` tra cứu trạng thái `m`, `v`, `velocity` theo `var.id()`.
