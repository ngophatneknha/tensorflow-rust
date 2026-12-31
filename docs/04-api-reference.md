# 04 — Tài liệu Tham chiếu API (Rust `tf_rs` & Python `tensorflow_rs`)

Bảng tra cứu các API chính, gồm Functional API và huấn luyện nhiều nhánh. Xem [quy ước về shape, kiểu số và gradient](06-quality.md).

---

## 1. Tensor & Multi-DType (`tf_core` / `tf_rs`)

### Khởi tạo & Ép kiểu
| Rust (`tf_rs::Tensor`) | Python (`tensorflow_rs as tf`) | Mô tả |
|---|---|---|
| `Tensor::scalar(3.0)` | `tf.constant(3.0)` | Tensor 0-D (scalar) |
| `Tensor::from_1d(&[1.0, 2.0])` | `tf.constant([1.0, 2.0])` | Tensor 1-D |
| `Tensor::from_2d(&[&[1.0, 2.0], &[3.0, 4.0]])?` | `tf.constant([[1.0, 2.0], [3.0, 4.0]])` | Tensor 2-D |
| `Tensor::from_vec(data, [2, 3])?` | `tf.constant(np_arr)` / `tf.constant(memview)` | Tạo từ `Vec` hoặc PEP-3118 buffer (NumPy, `array.array`, `memoryview`) |
| `Tensor::from_vec_f64` / `i32` / `i64` / `u8` / `bool` | `tf.constant(data, dtype="float64")` | Khởi tạo Multi-DType (`float16`, `bfloat16`, `float32`, `float64`, `int32`, `int64`, `uint8`, `bool`) |
| `t.cast(DType::F16)` | `t.cast("float16")` / `tf.cast(t, "float16")` | Chuyển đổi DType |
| `Tensor::zeros([3, 4])` / `ones` / `full` / `eye` | `tf.zeros([3, 4])` / `tf.ones([3, 4])` | Khởi tạo cấp phát trực tiếp từ `BFCAllocator` |
| `Tensor::arange(0.0, 10.0, 2.0)?` / `linspace` | — | Dãy số cách đều |
| `Tensor::rand_uniform` / `rand_normal` | `tf.random.uniform` / `tf.random.normal` | Khởi tạo ngẫu nhiên (đặt seed qua `set_global_seed` / `tf.random.set_seed`) |

### Shape, Views, Slicing & Copy-on-Write
| Rust | Python | Ghi chú |
|---|---|---|
| `t.reshape(&[2, -1])?` | `t.reshape([2, -1])` / `tf.reshape(t, [2, -1])` | Zero-copy nếu contiguous, hỗ trợ `-1` |
| `t.transpose()?` / `t.permute(&[0, 2, 1])?` / `t.transpose_axes(-2, -1)?` | `t.transpose()` / `tf.transpose(t)` | Zero-copy O(1) |
| `t.expand_dims(0)?` / `t.squeeze(None)?` / `t.broadcast_to([4, 3])?` | `t[:, None]` | Chèn/xóa trục size 1 & broadcast view |
| `t.slice(&[SliceArg::range(Some(1), Some(3), 1), SliceArg::range(None, None, -1), SliceArg::NewAxis])?` | `t[1:3, ::-1, None]`, `t[..., -1]` | Hỗ trợ chỉ số âm, bước nhảy âm, `Ellipsis`, `NewAxis` |
| `t.boolean_mask(&mask)?` | `t[t > 3.0]` / `tf.boolean_mask(t, mask)` | Lọc phần tử theo mask boolean |
| `Tensor::concat(&[&a, &b], 0)?` / `Tensor::stack(&[&a, &b], 0)?` | `tf.concat([a, b], axis=0)` | Ghép theo trục có sẵn. Rust còn hỗ trợ xếp chồng theo trục mới. |
| `t.relu_inplace()?` / `sub_inplace` / `add_scalar_inplace` / `mul_scalar_inplace` | — | Copy-on-Write (`0` cấp phát khi `t.ref_count() == 1`) |

### Đại số tuyến tính, Einstein Summation & Spatial Ops
| Rust | Python | Mô tả |
|---|---|---|
| `a.matmul(&b)?` | `a @ b` / `tf.matmul(a, b)` | Nhân ma trận 2D & batched N-D có broadcast |
| `Tensor::einsum("bhqd,bhkd->bhqk", &[&q, &k])?` | `tf.einsum("bhqd,bhkd->bhqk", q, k)` | Einstein summation (có fast-path batched `matmul` & vi phân tự động!) |
| `x.conv2d(&k, [1, 1], Padding::Same)?` | qua `Conv2D` layer | Tích chập 2D NHWC (`[N,H,W,C]` × `[Kh,Kw,Cin,Cout]`) |
| `x.max_pool2d([2, 2], [2, 2], Padding::Valid)?` | qua `MaxPool2D` layer | Max pooling 2D NHWC |
| `x.sum()?`, `sum_axes`, `mean`, `mean_axes`, `max_axes`, `min_axes`, `argmax` | `t.sum(axis=...)`, `t.mean(axis=...)` | Các phép giảm chiều (reductions) |
| `x.relu()`, `leaky_relu`, `sigmoid`, `softplus`, `tanh`, `gelu`, `softmax(-1)`, `log_softmax(-1)` | `t.relu()`, `t.sigmoid()`, `t.tanh()`, `t.gelu()`, `t.softmax()` | Hàm kích hoạt ổn định số học |

### Thống kê Bộ nhớ (`BFCAllocator`)
```rust
let stats = tf_rs::BFCAllocator::global().stats();
println!("pool_hits={}, bytes_in_use={}", stats.pool_hits, stats.bytes_in_use);
```
```python
stats = tf.allocator_stats()
# {'num_allocs': ..., 'pool_hits': ..., 'pool_misses': ..., 'bytes_in_use': ..., 'peak_bytes_in_use': ..., 'cached_bytes': ...}
```

---

## 2. Automatic Differentiation (`tf_autograd` / `tf.GradientTape`)

### Đạo hàm bậc 1 & Bậc cao (Higher-Order Nested Tapes)
**Rust:**
```rust
use tf_rs::{GradientTape, Tensor, Variable};

let x = Variable::new(Tensor::scalar(3.0));
let tape2 = GradientTape::new();
let dy_dx = {
    let tape1 = GradientTape::new();
    let y = x.read().pow_scalar(3.0)?; // x^3
    tape1.gradient_one_tracked(&y, x.id())?.unwrap() // 3x^2 = 27
};
let d2y_dx2 = tape2.gradient_one(&dy_dx, x.id())?.unwrap(); // 6x = 18
```

**Python:**
```python
import tensorflow_rs as tf

x = tf.Variable(3.0)
with tf.GradientTape() as tape2:
    with tf.GradientTape() as tape1:
        y = x ** 3.0
    dy_dx = tape1.gradient(y, x)      # 27.0
d2y_dx2 = tape2.gradient(dy_dx, x)    # 18.0
```

### Custom Gradient (`@tf.custom_gradient` / Straight-Through Estimator)
```rust
use std::sync::Arc;
use tf_rs::{Tensor, TrackedTensor};

// Forward: round(x); Backward: truyền thẳng grad_out không đổi (STE)
let q = TrackedTensor::custom_gradient(
    &[&x],
    rounded_tensor,
    Arc::new(|grad_out: &TrackedTensor| Ok(vec![grad_out.clone()])),
);
```

### Jacobian & Forward-Mode JVP
```rust
// Reverse-mode Full Jacobian: shape [...y.shape, ...x.shape]
let jac = tape.jacobian(&y, &x)?;

// Forward-mode JVP: tính (f(x), J_f(x) · v) trong 1 lượt forward
let (primal, jvp) = tf_rs::forward_jvp(x_raw, tangent_v, |dx| dx.pow_scalar(3.0))?;
```
```python
# Python Jacobian & Forward-mode DualTensor
jac = tape.jacobian(y, x)

dx = tf.autodiff.DualTensor(3.0, 1.0)
dy = dx ** 3.0  # dy.primal == 27.0, dy.jvp == 27.0
```

---

## 3. Keras-like Modeling (`tf_nn` / `tf_rs::keras` / `tf.keras`)

### Các thành phần có sẵn
* **Layers**: `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `LayerNorm`, `ActivationLayer`
* **Initializers**: `Zeros`, `Ones`, `Constant(f32)`, `RandomNormal`, `RandomUniform`, `GlorotUniform`, `HeNormal`
* **Losses**: `MeanSquaredError`, `BinaryCrossentropy`, `CategoricalCrossentropy`, `SparseCategoricalCrossentropy`
* **Optimizers**: `SGD` (`.with_momentum()`, `.with_weight_decay()`), `Adam` (`.with_betas()`, `.with_weight_decay()`), `RMSprop` (`.with_rho()`)
* **Model**: `Sequential` (`.add()`, `.summary()`, `.count_params()`, `.train_step()`, `.fit()`, `.predict()`, `.evaluate_loss()`, `.evaluate_accuracy()`, `.save_weights()`, `.load_weights()`)

### Ví dụ nhanh (Rust)
```rust
use tf_rs::keras::{Activation, Adam, Dense, MeanSquaredError, Sequential};
use tf_rs::{set_global_seed, Tensor};

set_global_seed(42);
let mut model = Sequential::new();
model
    .add(Dense::new(2, 8, Activation::Tanh))
    .add(Dense::new(8, 1, Activation::Sigmoid));

let mut opt = Adam::new(0.05);
model.fit(&x, &y, &MeanSquaredError, &mut opt, 400, 4, false, false)?;
model.save_weights("xor_weights.json")?;
```

### Ví dụ nhanh (Python)
```python
import tensorflow_rs as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(2, 8, activation="tanh"),
    tf.keras.layers.Dense(8, 1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="mse", learning_rate=0.05)
losses = model.fit(X, Y, epochs=400, batch_size=4)
model.save_weights("xor_weights.json")
```

---

## 4. Static Graph IR (`tf_graph` / `tf_rs::graph`)

```rust
use std::collections::HashMap;
use tf_rs::graph::Graph;
use tf_rs::Tensor;

let mut g = Graph::new();
let x = g.placeholder("x");
let c1 = g.constant("c1", Tensor::from_1d(&[2.0, 3.0]));
let c2 = g.constant("c2", Tensor::from_1d(&[4.0, 5.0]));
let c_prod = g.mul(c1, c2); // Sẽ được gộp thành hằng [8, 15]
let out = g.relu(g.add(x, c_prod));

let folded = g.fold_constants()?; // Pass Constant Folding
let mut feeds = HashMap::new();
feeds.insert("x", Tensor::from_1d(&[-10.0, 5.0]));
let res = g.run(&[out], &feeds)?; // Tự động áp dụng Dead Code Elimination
```

## 5. Functional API và huấn luyện nhiều nhánh

| Rust trong `tf_rs::keras` | Python | Chức năng |
|---|---|---|
| `SymbolicNode::input([2])` | `tf.keras.Input(shape=(2,))` | Khai báo kích thước một mẫu |
| `x.apply(layer)` hoặc `x.apply_shared(arc)` | `layer(x)` | Thêm một nút xử lý |
| `x.add(&y)` | `x + y` hoặc `tf.keras.layers.Add()([x, y])` | Cộng hai nhánh cùng shape |
| `SymbolicNode::concat(&[x, y], -1)?` | `tf.keras.layers.Concatenate()([x, y])` | Ghép đặc trưng |
| `FunctionalModel::new(&[x], &[y])?` | `tf.keras.Model(x, y)` | Biên dịch đồ thị |
| `Model::fit` cùng `FitOptions` | `model.fit(..., prefetch=2, log_dir="logs/run")` | Nạp trước batch và ghi loss |

Với tensor thực, dùng `tf_rs::TrackedTensor::concat(&[&x, &y], -1)?` hoặc `tf.concat([x, y], axis=-1)`. Xem [hướng dẫn đầy đủ](05-functional-training.md) để biết cách dùng chung trọng số và huấn luyện nhiều đầu ra.
