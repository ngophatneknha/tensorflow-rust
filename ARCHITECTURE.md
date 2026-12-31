# Kiến trúc tensorflow-rust và các hướng phát triển

Tài liệu này ghi lại những phương án thiết kế từ giai đoạn đầu. Các bảng so sánh bên dưới giữ mốc Phase 1 để giải thích nguồn gốc các đề xuất. Xem [phạm vi hiện tại](README.md#what-works-today) và [hướng dẫn đọc mã nguồn](docs/01-codebase-guide.md) để kiểm tra tính năng đã triển khai.

## Luồng thực thi hiện tại

```mermaid
flowchart TD
    R["Ứng dụng Rust · tf-rs"] --> N["tf-nn · mô hình và huấn luyện"]
    R --> M["tf-ml · học máy trên dữ liệu bảng"]
    M --> T
    P["Ứng dụng Python · tensorflow_rs"] --> B["tf-python · PyO3"]
    B --> N
    B --> A["tf-autograd · GradientTape"]
    N --> A
    R --> G["tf-graph · đồ thị tĩnh"]
    G --> T["tf-core · Tensor và CPU"]
    A --> T
```

Một lần gọi `fit` đi từ mô hình qua các lớp, ghi phép toán lên tape rồi truyền gradient về biến. Optimizer cập nhật mỗi biến dùng chung một lần. Đồ thị tĩnh trong `tf-graph` có bộ thực thi riêng. Xem [ví dụ CNN](docs/05-functional-training.md) để lần theo một lần huấn luyện.

---

## 1. Bản đồ toàn cảnh 12 phân hệ của TensorFlow

```mermaid
flowchart TB
    subgraph Frontend["1. Frontends & User APIs"]
        PY["Python API (PyO3 + NumPy/DLPack + @tf.function)"]
        RS["Rust Native API (tf-rs)"]
        KERAS["Keras 3-Style Modeling (Sequential / Functional / Subclass)"]
    end

    subgraph Engine["2. Execution, Autodiff & Compiler Core"]
        EAGER["Eager Runtime & Op Dispatcher"]
        AUTOGRAD["Autograd Engine (GradientTape, Higher-Order, Forward JVP, Custom Grad)"]
        TRACER["@tf.function Tracer & AutoGraph (AST -> tf.cond / tf.while_loop)"]
        IR["Graph IR & Grappler Passes (Fusion, CSE, Layout NCHW/NHWC, Memory Plan)"]
        JIT["Mini-XLA / Codegen (Cranelift/LLVM CPU + WGSL/PTX GPU Fusion)"]
    end

    subgraph DataTypes["3. Tensor & Data Layer"]
        TENSOR["Tensor + Multi-DType (f16/bf16/f32/f64/i8..i64/complex/string)"]
        SPECIAL["SparseTensor / RaggedTensor / TensorArray"]
        TFDATA["tf.data Async Pipeline (map/shuffle/batch/prefetch AUTOTUNE)"]
    end

    subgraph Kernels["4. Op Registry & Hardware Backends"]
        OPREG["OpRegistry (12 Op Families: math, linalg, nn, signal, image, strings)"]
        ALLOC["BFC Memory Allocator + Copy-on-Write + Intra/Inter-op Thread Pools"]
        CPU["CPU Backend (SIMD AVX2/NEON, Blocked GEMM, Winograd Conv)"]
        WGPU["GPU Portable (wgpu / WGSL: Vulkan, Metal, DX12, WebGPU)"]
        CUDA["GPU NVIDIA (CUDA / cuBLAS / NVRTC)"]
        WASM["WebAssembly / Embedded Edge (Mini-TFLite + INT8/INT4 Quant)"]
    end

    subgraph Ecosystem["5. Production Ecosystem"]
        SAVED["SavedModel / ONNX / Safetensors I/O"]
        DIST["tf.distribute (Mirrored, MultiWorker AllReduce, DTensor SPMD)"]
        OBS["TensorBoard Event Writer + Chrome/Perfetto Profiler + NaN Debugger"]
    end

    Frontend --> Engine
    Frontend --> DataTypes
    Engine --> Kernels
    DataTypes --> Kernels
    Engine --> Ecosystem
```

---

## 2. Phân tích chi tiết từng phân hệ & Gap so với Phase 1 hiện tại

| # | Phân hệ TensorFlow | Thành phần thực tế trong TF | Phase 1 hiện có | Cần mở rộng để đạt chuẩn TF |
|---|---|---|---|---|
| **1** | **Tensor & Type System** | `f16`, `bf16`, `f32`, `f64`, `i8..i64`, `u8`, `bool`, `complex64/128`, `string`, `qint8`; `SparseTensor`, `RaggedTensor`, `TensorArray`; NumPy/DLPack zero-copy | Chỉ `f32` storage + `DType` metadata; strided views cơ bản | Enum `Storage` đa kiểu (`TypedBuffer`), fancy slicing (`t[:, 1:4, ::-1, None]`), boolean masking, `SparseTensor`/`RaggedTensor`, `rust-numpy` & DLPack zero-copy |
| **2** | **Memory & Runtime** | `BFCAllocator` (memory pool chống phân mảnh), Copy-on-Write in-place ops, tách `intra_op` vs `inter_op` thread pool, async device streams | `Arc<Vec<f32>>` cấp phát mới mỗi op; 1 pool Rayon | Pool allocator (`BFCAllocator`), `Arc::make_mut` in-place mutation khi `strong_count == 1`, async command queue cho GPU |
| **3** | **Op Registry & ~1,400 Ops** | `tf.math`, `tf.linalg` (`einsum`, `svd`, `qr`, `cholesky`, `eigh`), `tf.nn` (Conv1D/2D/3D, Depthwise, TransposeConv, FlashAttention, CTC), `tf.signal` (FFT/STFT), `tf.image` | ~35 ops cốt lõi (`add..matmul`, `conv2d`, `max_pool2d`, activations, reductions) | Kiến trúc `OpRegistry` theo `(OpKey, Device, DType)` tránh `match` khổng lồ; `einsum`, Conv1D/3D/Transpose/Depthwise, `linalg`, `signal` (FFT), `image`, shape inference symbolic (`[None, H, W, C]`) |
| **4** | **Autodiff (`tf.GradientTape`)** | Reverse-mode, **Higher-order** (tape lồng nhau tính Hessian/WGAN-GP/PINNs), **Forward-mode JVP** (`ForwardAccumulator`), `jacobian`/`batch_jacobian`, `@tf.custom_gradient`, **Gradient Checkpointing** (`recompute_grad`) | First-order reverse-mode `GradientTape` + `Variable` | Chuyển `BackwardOp` dùng `TrackedTensor` để hỗ trợ đạo hàm bậc cao; thêm `ForwardAccumulator`, `custom_gradient`, `jacobian`, `recompute_grad` |
| **5** | **Graph Mode, `@tf.function` & Compiler** | Tracing thành `ConcreteFunction`, **AutoGraph** (biến `if`/`for`/`while` thành `tf.cond`/`tf.while_loop`), **Grappler** (fusion, CSE, layout opt), **XLA/MLIR** sinh kernel GPU/CPU | `tf-graph` DAG cơ bản + Constant Folding + DCE | Symbolic tracing (`@tf.function` Python + proc-macro `#[tf_function]` Rust), control-flow nodes (`Cond`, `While`), **Operator Fusion** (nhóm chuỗi elementwise thành 1 kernel duy nhất), sinh mã JIT (Cranelift/WGSL) |
| **6** | **Hardware Backends** | CPU (Eigen/oneDNN/SIMD), CUDA (cuBLAS/cuDNN), ROCm, Metal, TPU, PluggableDevice | `CpuBackend` thuần Rust + Rayon | **CPU SIMD** (AVX2/NEON micro-kernel GEMM + `im2col`/Winograd Conv2D), **`tf-backend-wgpu`** (đa nền tảng Mac/AMD/NVIDIA/Web), **`tf-backend-cuda`** (`cudarc` + cuBLAS), target **WASM** chạy trình duyệt |
| **7** | **`tf.data` ETL Pipeline** | Lazy iterator DAG: `from_tensor_slices`, `TFRecord`, `Parquet`, `map(parallel)`, `shuffle(buffer)`, `padded_batch`, `interleave`, **`prefetch(AUTOTUNE)`** | `Dataset` in-memory đơn giản | Streaming iterator trait (`DataPipeline`), multi-threaded worker pool `map` + bounded channel `prefetch` chồng lấp CPU ETL với GPU training, đọc `TFRecord`/CSV/ImageFolder |
| **8** | **Keras High-Level API** | 3 chế độ: `Sequential`, **Functional API (DAG)**, **Model Subclassing**; RNN/LSTM/GRU, **Transformer / MultiHeadAttention / Embedding / RoPE**, `BatchNorm`, Callbacks, LR Schedules, Metrics, Mixed Precision (`LossScaleOptimizer`), Gradient Clipping | `Sequential`, 7 layers cơ bản, 4 losses, 3 optimizers | **Functional Graph Model** (ResNet, U-Net, Transformer), `BatchNorm` (running stats EMA), `Embedding` + `MultiHeadAttention` + `LSTM`/`GRU`, `Callbacks` (`EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`), `Metrics`, `LR Schedules`, Mixed Precision (`f16`/`bf16`) |
| **9** | **Serialization & Edge Deployment** | **SavedModel** (Protobuf), **ONNX** import/export, **Safetensors** (zero-copy mmap), **TFLite** (INT8/INT4 quantization + runtime siêu nhẹ cho mobile/embedded) | Lưu/đọc weights JSON | `safetensors` (đề xuất dùng mmap), **ONNX importer** (load thẳng ResNet/BERT/Whisper/Llama từ PyTorch/TF!), **SavedModel** Protobuf reader/writer, Quantization (PTQ/QAT INT8/INT4) |
| **10** | **Distributed Training (`tf.distribute`)** | `MirroredStrategy` (multi-GPU AllReduce), `MultiWorkerMirroredStrategy` (multi-node Ring-AllReduce), `ParameterServer`, `DTensor` (SPMD tensor parallelism) | Chưa có | Abstraction `CollectiveOps` (`all_reduce`, `all_gather`, `broadcast`), `DataParallel` multi-GPU/multi-thread, Ring-AllReduce qua TCP/gRPC |
| **11** | **Observability & Debugging** | **TensorBoard** (`tf.summary` ghi file `.tfevents`), **Profiler** (Chrome Trace / Perfetto), `tf.debugging.check_numerics` (bắt NaN/Inf) | Chưa có | Ghi file `.tfevents` chuẩn để mở trực tiếp bằng `tensorboard` thật! Xuất `trace.json` cho Perfetto/Chrome Tracing; hook `check_numerics` |
| **12** | **Python Interop (`tensorflow_rs`)** | Tương thích gần như drop-in `import tensorflow as tf`, release GIL khi tính toán, NumPy zero-copy, fancy indexing | `Tensor`, `Variable`, `GradientTape`, `Sequential` (chuyển qua Python list) | **Zero-copy NumPy** (`pyo3` + `rust-numpy`), `py.allow_threads` giải phóng GIL, slicing chuẩn Python (`x[1:5, :, None]`), hỗ trợ `tf.data`, `tf.linalg`, `tf.image`, `@tf.function` |

---

## 3. Những bài toán kỹ thuật khó nhất khi viết lại TensorFlow bằng Rust

Đây là 5 quyết định thiết kế mang tính sống còn — nếu chọn sai từ đầu sẽ phải đập đi viết lại sau này:

### 3.1. Ma trận bùng nổ `DType × Device × Op`
* **Vấn đề**: 10 kiểu dữ liệu × 4 thiết bị × 200 ops = **8,000 biến thể kernel**. Nếu viết tay bằng `match` lồng nhau, compile time sẽ rất chậm và code không thể bảo trì.
* **Giải pháp chuẩn Rust**:
  * Thiết kế `TypedStorage` enum (`F16`, `BF16`, `F32`, `F64`, `I32`, `I64`, `U8`, `Bool`) + macro sinh kernel tự động (`dispatch_float_dtype!`, `dispatch_all_dtypes!`).
  * Tách mỗi backend thành crate độc lập sau feature flags (`tf-backend-cpu`, `tf-backend-wgpu`, `tf-backend-cuda`) và đăng ký qua **`KernelRegistry`** runtime (tương tự `REGISTER_KERNEL_BUILDER` của TensorFlow C++).

### 3.2. Higher-Order Autodiff (Đạo hàm bậc 2, bậc 3)
* **Vấn đề**: Hiện tại trong `tf-autograd`, `BackwardOp::backward` nhận `&Tensor` thô và trả về `Tensor` thô -> đạo hàm bậc 1 cực nhanh, nhưng không thể lấy đạo hàm của chính đạo hàm (`tape2.gradient(dy_dx, x)`).
* **Giải pháp**: Khi chạy `tape.gradient(...)` bên trong một outer tape đang bật, `backward` phải gọi các phép toán qua `TrackedTensor` thay vì `Tensor` thô. (Tức là VJP là một hàm trên `TrackedTensor`, chỉ hạ xuống `Tensor` khi không có outer tape nào đang ghi -> **zero overhead cho bậc 1, hỗ trợ đầy đủ bậc N**!).

### 3.3. Chống cấp phát bộ nhớ lặp & Tối ưu tốc độ cạnh tranh với C++/Eigen
* **Vấn đề**: TensorFlow C++ nhanh không chỉ vì SIMD, mà vì:
  1. **Memory Pooling (`BFCAllocator`)**: tái sử dụng buffer thay vì gọi `malloc`/`free` hàng triệu lần mỗi epoch.
  2. **Copy-on-Write (`Arc::make_mut`)**: các phép elementwise (`relu`, `add`, `mul`) sửa trực tiếp in-place khi refcount = 1.
  3. **Operator Fusion**: thay vì `a + b -> RAM`, `relu -> RAM`, `mul -> RAM` (nghẽn băng thông bộ nhớ!), fuse cả chuỗi thành **1 vòng lặp / 1 GPU shader duy nhất**.
* **Giải pháp**: Xây `tf-graph` với pass **Elementwise Fusion** + `BFCAllocator` + micro-kernel GEMM (hoặc tùy chọn feature `blas`/`faer`/`gemm` cho tốc độ ngang OpenBLAS/MKL).

### 3.4. `@tf.function` & AutoGraph từ Python sang Rust
* **Vấn đề**: Trong TensorFlow Python, người dùng viết hàm Python bình thường có `if`, `for`, `while`, gắn `@tf.function`, và TensorFlow biến nó thành static graph.
* **Giải pháp thực tế**:
  * **Tầng 1 (Tracing thuần — giống `jax.jit` / `torch.export`)**: Chạy hàm Python với `SymbolicTensor` (không chứa dữ liệu thật, chỉ chứa `NodeId` + `Shape` + `DType`) để ghi lại `tf-graph::Graph`, cache theo signature `(shape, dtype)`. Làm được rất nhanh, sạch và cực kỳ hiệu quả!
  * **Tầng 2 (AutoGraph Python AST)**: Dùng module `ast` có sẵn trong Python để biến `if tensor_cond:` thành `tf.cond(...)` và `while tensor_cond:` thành `tf.while_loop(...)` trước khi trace.

### 3.5. Tương thích hệ sinh thái thực tế (Không bị "cô lập")
* Viết lại 100% từ đầu rất giá trị, nhưng một framework ML chỉ thực sự dùng được ngoài đời nếu **đọc/ghi được model & dữ liệu chuẩn**:
  * **Safetensors** (format chuẩn của HuggingFace, cực nhẹ, dễ viết thuần Rust 100%).
  * **ONNX** (Protobuf, giúp chạy được hàng nghìn model pretrained từ PyTorch/TF trên engine Rust của bạn!).
  * **TensorBoard `.tfevents`** (chỉ cần vài struct Protobuf là xem được biểu đồ loss/histogram trực tiếp trên TensorBoard thật!).

---

## 4. Các hướng định vị dự án (Nên chọn trọng tâm nào?)

Vì TensorFlow quá rộng, các dự án ML framework thành công bằng Rust (như *Burn*, *Candle*, *dfdx*, *Tract*) đều chọn **một hướng mũi nhọn rõ ràng** rồi mở rộng dần:

```mermaid
flowchart LR
    CORE["Nền tảng chung (Đã có Phase 1)\nTensor + Autograd + Keras + Graph + PyO3"]
    CORE --> A["Hướng A: Full-Stack Training Framework\n(Multi-DType + wgpu/CUDA + Functional Keras + Transformer + tf.data + TensorBoard)"]
    CORE --> B["Hướng B: Drop-in Python TensorFlow Engine\n(Zero-copy NumPy + Fancy Indexing + @tf.function + ONNX/SavedModel + 200+ ops)"]
    CORE --> C["Hướng C: Compiler & XLA-First Engine\n(Symbolic Graph IR + Fusion + JIT WGSL/Cranelift + Higher-Order AD + BFC Allocator)"]
    CORE --> D["Hướng D: Edge / Inference & Quantization\n(Mini-TFLite + INT8/INT4 + ONNX/Safetensors + WASM trình duyệt)"]
```

---

## 5. Lộ trình đề xuất theo 5 Milestone (Nếu muốn xây dựng toàn diện theo chiều sâu)

1. **Milestone 2 — Production Tensor & Python Core**:
   - Multi-DType (`f16`, `bf16`, `f32`, `f64`, `i32`, `i64`, `bool`), fancy slicing (`[.., 1:4, None]`), broadcasting nâng cao, `einsum`.
   - Zero-copy NumPy (`rust-numpy`) + giải phóng GIL (`allow_threads`) trong `tf-python`.
   - Higher-order `GradientTape`, `@tf.custom_gradient`, `jacobian`.
   - `BFCAllocator` + Copy-on-Write in-place ops.
2. **Milestone 3 — Modern Deep Learning & Data Pipeline**:
   - **Functional API** (`Model(inputs, outputs)` hỗ trợ skip connection / multi-branch).
   - Layers hiện đại: `BatchNormalization`, `GroupNorm`, `RMSNorm`, `Embedding`, `MultiHeadAttention`, `LSTM`/`GRU`, `Conv2DTranspose`, `DepthwiseConv2D`.
   - **`tf.data` async pipeline** (`map`, `shuffle`, `batch`, `prefetch` đa luồng).
   - Callbacks (`EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`), LR Schedules, Metrics, Mixed Precision, **TensorBoard `.tfevents` writer**.
   - Benchmark & demo thật: **CNN trên MNIST/CIFAR-10** và **Mini-GPT Transformer** train được bằng cả Rust lẫn Python!
3. **Milestone 4 — GPU Acceleration & Graph Compiler (Mini-XLA)**:
   - **`tf-backend-wgpu`** (WGSL shaders chạy trên mọi GPU Vulkan/Metal/DX12) và/hoặc **`tf-backend-cuda`**.
   - **`@tf.function` tracing** hạ xuống `tf-graph` + **Operator Fusion** + Layout Optimization + Memory Planning.
4. **Milestone 5 — Ecosystem & Deployment**:
   - `safetensors` + **ONNX** importer/exporter + **SavedModel** Protobuf.
   - Quantization (INT8/INT4) + WASM build (chạy trên trình duyệt).
   - `tf.distribute` (Multi-GPU / Multi-worker AllReduce).
