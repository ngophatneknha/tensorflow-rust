# 02 — Cẩm nang thực hành: Tự mở rộng tính năng mới (Step-by-Step)

Tài liệu này hướng dẫn từng bước cụ thể cách bạn tự thêm **Op mới**, **Layer/Loss/Optimizer mới**, **Hardware Backend (GPU) mới**, và **Python API mới** theo đúng kiến trúc chuẩn của `tensorflow-rust`.

---

## Recipe 1: Thêm một phép toán (Op) mới xuyên suốt cả 5 tầng

Giả sử bạn muốn thêm hàm kích hoạt **`SiLU` / `Swish`** ($\text{silu}(x) = x \cdot \sigma(x)$) hoặc một phép toán nguyên thủy mới như `rsqrt` ($1/\sqrt{x}$).

### Bước 1 — Thêm kernel vào `tf-core`
1. Nếu là phép toán unary/binary đơn giản, thêm variant vào `UnaryOp` hoặc `BinaryOp` trong `crates/tf-core/src/backend/mod.rs`.
   * Nếu là phép toán chuyên biệt (ví dụ `conv2d_transpose`, `gather_nd`, `top_k`), thêm một method mới vào `pub trait Backend`.
2. Cài đặt kernel trong `crates/tf-core/src/backend/cpu.rs` (ví dụ thêm nhánh trong `apply_unary` hoặc implement method trên `CpuBackend`).
   * *Mẹo hiệu năng*: dùng `PAR_THRESHOLD` (`16_384`) để chỉ bật `rayon` cho tensor đủ lớn; tensor nhỏ chạy tuần tự để LLVM tự SIMD auto-vectorize.
3. Expose method trên `Tensor` trong `crates/tf-core/src/tensor.rs`:
   ```rust
   pub fn silu(&self) -> Result<Self> {
       self.unary_op(UnaryOp::Silu)
   }
   ```

### Bước 2 — Thêm quy tắc đạo hàm VJP vào `tf-autograd`
1. Thêm variant vào `BackwardOp` trong `crates/tf-autograd/src/op.rs`:
   ```rust
   Silu {
       x: TrackedTensor,
   },
   ```
   > **Lưu ý Higher-Order AD**: Lưu `x: TrackedTensor` (không phải `Tensor`) và viết công thức backward bằng các phép toán của `TrackedTensor` để tự động hỗ trợ đạo hàm bậc 2, bậc 3!
2. Thêm `BackwardOp::Silu { x } => vec![x.id()]` trong `BackwardOp::input_ids()`.
3. Cài đặt VJP trong `BackwardOp::backward_tracked(&self, grad_out: &TrackedTensor)`:
   Với $y = x \cdot \sigma(x)$, ta có $\frac{dy}{dx} = \sigma(x) \cdot (1 + x \cdot (1 - \sigma(x)))$:
   ```rust
   BackwardOp::Silu { x } => {
       let sig = x.sigmoid()?;
       let one = TrackedTensor::constant(Tensor::scalar(1.0));
       let local = sig.mul(&one.add(&x.mul(&one.sub(&sig)?)?)?)?;
       Ok(vec![(x.id(), grad_out.mul(&local)?)])
   }
   ```
4. Expose method trên `TrackedTensor` trong `crates/tf-autograd/src/variable.rs`:
   ```rust
   pub fn silu(&self) -> Result<TrackedTensor> {
       let out = self.data.silu()?;
       Ok(TrackedTensor::from_op(out, BackwardOp::Silu { x: self.clone() }))
   }
   ```

### Bước 3 — (Tùy chọn) Thêm vào `tf-graph`, `DualTensor` và `tf-python`
* **Forward-mode AD**: thêm `DualTensor::silu` trong `crates/tf-autograd/src/forward.rs`.
* **Static Graph**: thêm `OpKind::Silu` trong `crates/tf-graph/src/lib.rs` (cập nhật `Graph::silu` và `eval_op`).
* **Python**: thêm method `fn silu(&self) -> PyResult<Self>` trên `PyTensor` trong `crates/tf-python/src/lib.rs` và re-export tại `crates/tf-python/python/tensorflow_rs/__init__.py`.

### Bước 4 — BẮT BUỘC: Viết Numerical Finite-Difference Gradient Check
Đừng bao giờ tin hoàn toàn vào đạo hàm tính nhẩm! Hãy luôn kiểm chứng bằng công thức sai phân trung tâm:
$$\frac{\partial L}{\partial x_i} \approx \frac{L(x + \epsilon e_i) - L(x - \epsilon e_i)}{2\epsilon}$$

Dùng helper `numerical_grad` trong [tests/common/mod.rs](../crates/tf-rs/tests/common/mod.rs) để đối chiếu đạo hàm.
```rust
#[test]
fn test_silu_gradient_check() {
    let x_raw = Tensor::from_1d(&[-1.5, -0.2, 0.4, 2.1]);
    let x_var = Variable::new(x_raw.clone());
    let tape = GradientTape::new();
    let y = x_var.read().silu().unwrap().square().unwrap().sum().unwrap();
    let analytic = tape.gradient_one(&y, x_var.id()).unwrap().unwrap();

    let numeric = numerical_grad(&x_raw, 1e-3, |x| {
        x.silu().unwrap().square().unwrap().sum().unwrap()
    });
    assert_close(&analytic.to_vec().unwrap(), &numeric, 2e-3);
}
```

---

## Recipe 2: Thêm một Layer mới trong `tf-nn`

Mọi layer chỉ cần implement trait `Layer` trong `crates/tf-nn/src/layers.rs`:

```rust
pub trait Layer: Send + Sync {
    fn name(&self) -> &str;
    fn layer_type(&self) -> &'static str;
    fn call(&self, input: &TrackedTensor, training: bool) -> Result<TrackedTensor>;
    fn trainable_variables(&self) -> Vec<Variable>;
}
```

### Ví dụ mẫu 1: `RMSNorm` (dùng trong Llama / Gemma)
```rust
#[derive(Debug, Clone)]
pub struct RMSNorm {
    name: String,
    pub weight: Variable,
    pub epsilon: f32,
}

impl RMSNorm {
    pub fn new(features: usize, epsilon: f32) -> Self {
        let name = format!("rms_norm_{features}");
        let weight = Variable::named(Tensor::ones([features]), format!("{name}/weight"), true);
        Self { name, weight, epsilon }
    }
}

impl Layer for RMSNorm {
    fn name(&self) -> &str { &self.name }
    fn layer_type(&self) -> &'static str { "RMSNorm" }

    fn call(&self, input: &TrackedTensor, _training: bool) -> Result<TrackedTensor> {
        let ms = input.square()?.mean_axes(&[-1], true)?;
        let inv_rms = ms.add_scalar(self.epsilon)?.sqrt()?;
        input.div(&inv_rms)?.mul(&self.weight.read())
    }

    fn trainable_variables(&self) -> Vec<Variable> {
        vec![self.weight.clone()]
    }
}
```
> Nhờ `TrackedTensor` tự động ghi mọi phép toán (`square`, `mean_axes`, `sqrt`, `div`, `mul`), bạn **không cần viết 1 dòng code backward nào** cho `RMSNorm` — autograd lo toàn bộ!

### Ví dụ mẫu 2: Layer có trạng thái không huấn luyện (`BatchNormalization`)
Với `BatchNormalization`, `running_mean` và `running_var` là `Variable::named(..., false)` (**`trainable = false`**) để:
* Khi `training == true`: tính `batch_mean`, `batch_var` theo các trục `[0, 1, 2]` (NHWC) hoặc `[0]` (2D), cập nhật EMA `running_mean.assign(...)` (không ghi vào tape), và chuẩn hóa bằng thống kê batch.
* Khi `training == false` (`predict`/`evaluate`): dùng `running_mean.value()` và `running_var.value()`.
* `trainable_variables()` chỉ trả về `[gamma, beta]` (không trả về `running_mean`/`running_var`).

---

## Recipe 3: Tự viết một Hardware Backend mới (ví dụ `wgpu` hoặc `CUDA`)

Kiến trúc `tf-core` đã tách sẵn toàn bộ kernel ra sau trait `Backend`. Để thêm GPU backend (ví dụ `tf-backend-wgpu`):

1. **Tạo crate mới**: `crates/tf-backend-wgpu` và thêm vào `members` trong root `Cargo.toml` (đặt sau feature flag tùy chọn để không bắt buộc máy không có GPU phải build).
2. **Mở rộng `Storage`** trong `crates/tf-core/src/backend/mod.rs`:
   ```rust
   pub enum Storage {
       Cpu(CpuBuffer),
       /// Device-resident buffer (downcast bởi backend tương ứng, ví dụ Arc<wgpu::Buffer>)
       External(Arc<dyn std::any::Any + Send + Sync>, DType, usize),
   }
   ```
   *(Thiết kế `External(Arc<dyn Any + Send + Sync>)` giúp `tf-core` không bị phụ thuộc vòng vào `tf-backend-wgpu` hay `tf-backend-cuda`!)*
3. **Thêm hàm chuyển thiết bị (`Tensor::to_device(&self, device: Device) -> Result<Tensor>`)**:
   * `Cpu -> Gpu(id)`: gọi `backend_for(Gpu(id))?.from_cpu_slice(...)`
   * `Gpu(id) -> Cpu`: gọi `backend_for(Gpu(id))?.to_cpu_vec(...)`
4. **Cài đặt `impl Backend for WgpuBackend`** và đăng ký vào global registry `register_backend(Device::Gpu(0), Box::new(WgpuBackend::new()?))` trong `crates/tf-core/src/backend/mod.rs`.
5. **Kiểm chứng chéo (Parity Test)**: Với mọi op, tạo tensor ngẫu nhiên trên CPU, copy sang GPU, chạy cùng một op trên cả 2 thiết bị, copy kết quả GPU về CPU và kiểm tra `assert_close(cpu_res, gpu_res, 1e-4)`!

---

## Recipe 4: Expose tính năng mới ra Python (`tf-python`)

1. **Thêm hàm/method trong `crates/tf-python/src/lib.rs`**:
   * Dùng `coerce_tracked(obj)` để tự động chấp nhận `PyTensor`, `PyVariable`, `NumPy ndarray`, `array.array`, `memoryview`, Python `list`, hoặc `float`.
   * Đăng ký class bằng `m.add_class::<...>()` và function bằng `m.add_function(wrap_pyfunction!(..., m)?)` trong `fn _tensorflow_rs(...)`.
2. **Giải phóng GIL đúng cách cho phép tính nặng**:
   * Luôn dùng `py.allow_threads(|| ...)` cho các vòng lặp lâu (`fit`, `predict`, `matmul` lớn không ghi tape).
   * **Cảnh báo quan trọng**: `GradientTape` dùng `thread_local!`. Không gọi `record_op` từ một worker thread khác với thread đang giữ `GradientTape`! Trong `Sequential::fit`, `GradientTape` được tạo *bên trong* closure của `py.allow_threads` nên vẫn nằm trên đúng cùng 1 OS thread -> hoàn toàn an toàn.
3. **Cập nhật Python wrapper** tại `crates/tf-python/python/tensorflow_rs/__init__.py` để giữ API đẹp chuẩn TensorFlow (`tf.keras.layers.*`, `tf.nn.*`, ...).
4. **Test nhanh không cần cài wheel**:
   ```bash
   cargo build -p tf-python --features extension-module
   cp target/debug/lib_tensorflow_rs.so crates/tf-python/python/tensorflow_rs/_tensorflow_rs.so
   PYTHONPATH=crates/tf-python/python python3 crates/tf-python/tests/test_tensorflow_rs.py
   rm -f crates/tf-python/python/tensorflow_rs/_tensorflow_rs.so
   ```
   Hoặc cài editable bằng `maturin`:
   ```bash
   pip install maturin
   cd crates/tf-python && maturin develop --release
   ```
