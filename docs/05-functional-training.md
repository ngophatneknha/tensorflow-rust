# 05 — Huấn luyện CNN có kết nối tắt trong Rust và Python

Ví dụ này phân loại đường kẻ dọc và ngang trên ảnh xám 6 × 6. Hai chương trình dùng cùng kiến trúc, cùng dữ liệu và cùng seed. Mục đích là kiểm tra toàn bộ luồng từ khai báo đồ thị đến đọc loss bằng TensorBoard.

## 1. Chạy ví dụ

Từ thư mục gốc trên Windows, chạy lệnh sau trong PowerShell với Rust stable, Clippy, rustfmt, Python và trình liên kết phù hợp với Rust.

```powershell
.\scripts\check.ps1 -Examples
```

Script ưu tiên bộ Rust trong `.rust-local` nếu thư mục này đã có sẵn. Trên máy khác, script dùng Cargo trong PATH. Bỏ `-Examples` để chỉ kiểm tra định dạng, Clippy, test Rust, build extension và test Python. Extension dùng để kiểm thử được đặt trong `target/python`. Script khôi phục biến môi trường khi kết thúc.

Để chạy riêng từng ví dụ với Cargo và gói Python đã cài, dùng các lệnh sau từ thư mục gốc.

```bash
cargo run --locked -p tf-rs --example residual_cnn
python crates/tf-python/examples/residual_cnn.py
```

Xem mã đầy đủ của [ví dụ Rust](../crates/tf-rs/examples/residual_cnn.rs) và [ví dụ Python](../crates/tf-python/examples/residual_cnn.py). Hai ví dụ tự tạo dữ liệu, không tải tập ảnh từ Internet.

Nếu cần giao diện theo dõi, cài `tensorboard` trong môi trường Python rồi chạy lệnh sau từ thư mục gốc.

```bash
tensorboard --logdir=logs
```

Mở địa chỉ do TensorBoard in ra, chọn **Scalars** và tìm `train/loss`. Hai thư mục `logs/residual-rust` và `logs/residual-python` tương ứng với hai lần chạy. Mỗi lần gọi `fit` có `log_dir` sẽ tạo một file mới và bắt đầu từ bước 1. Để so sánh nhiều cấu hình, dùng thư mục riêng cho từng cấu hình.

## 2. Đọc kiến trúc

| Bước | Phép tính | Kích thước đầu ra | Tham số |
|---|---|---|---:|
| Input | Ảnh NHWC | B × 6 × 6 × 1 | 0 |
| Stem | Conv 3 × 3, 4 kênh, ReLU | B × 6 × 6 × 4 | 40 |
| Nhánh chính | Conv 3 × 3, ReLU rồi Conv 3 × 3 tuyến tính | B × 6 × 6 × 4 | 296 |
| Kết nối tắt | ReLU(stem + nhánh chính) | B × 6 × 6 × 4 | 0 |
| Flatten | Trải phẳng mỗi ảnh | B × 144 | 0 |
| Phân loại | Dense tuyến tính | B × 2 | 290 |
| **Tổng** | | | **626** |

Cả ba phép tích chập dùng `padding="same"` và stride 1. Hai đầu vào của Add phải có cùng kích thước. Nếu nhánh chính đổi số kênh, có thể chiếu nhánh tắt qua Conv 1 × 1 để khớp kích thước. Lớp cuối trả về logits cho `SparseCategoricalCrossentropy::new(true)`.

### Kết quả kiểm tra trên CPU

Hai ví dụ dùng seed 42, Adam với learning rate 0,01, 15 epoch, batch size 4 và prefetch 2. Trong lần kiểm tra trên Windows x86-64, cả Rust và Python đều cho loss **0,786763** ở epoch 1 và **0,017965** ở epoch 15. TensorBoard đọc được 15 bản ghi của mỗi chương trình. Từng cặp giá trị sai khác dưới 10⁻⁶.

Mỗi lớp có 6 vị trí đường kẻ. Khi giảm độ sáng từ 1,0 xuống 0,7 trên cùng 12 mẫu, cả hai chương trình đều dự đoán đúng 12 mẫu. Phép thử này chỉ kiểm tra khả năng xử lý thay đổi độ sáng trên các mẫu đã thấy. Muốn đo khả năng khái quát hóa, cần tập đánh giá độc lập.

## 3. Xây đồ thị nhiều đầu vào và đầu ra

Đoạn Python dưới đây dùng chung một lớp Dense cho hai nhánh. Mỗi lần gọi lớp tạo một nút tính toán riêng và cùng đọc một bộ trọng số.

```python
import tensorflow_rs as tf

a = tf.keras.Input(shape=(2,))
b = tf.keras.Input(shape=(2,))
shared = tf.keras.layers.Dense(2, 3, activation="tanh")
left, right = shared(a), shared(b)
pair = tf.keras.layers.Concatenate(axis=-1)([left, right])
total = tf.keras.layers.Add()([left, right])
model = tf.keras.Model(inputs=[a, b], outputs=[pair, total])
assert model.count_params() == 9

xs = [[[1.0, 0.0]], [[0.0, 1.0]]]
pair_value, total_value = model.predict(xs)
assert pair_value.shape == [1, 6]
assert total_value.shape == [1, 3]
model.compile(optimizer="adam", loss="mse")
history = model.fit(xs, [tf.zeros([1, 6]), tf.zeros([1, 3])], epochs=3)
```

Trong Rust, đưa trait `Model` vào phạm vi để gọi các phương thức huấn luyện.

```rust
use tf_rs::keras::{Activation, Dense, FunctionalModel, Model, SymbolicNode};
use tf_rs::{Result, Tensor};

fn main() -> Result<()> {
    let a = SymbolicNode::input([2]);
    let b = SymbolicNode::input([2]);
    let shared = Dense::new(2, 3, Activation::Tanh);
    let left = a.apply(shared.clone());
    let right = b.apply(shared);
    let total = left.add(&right);
    let pair = SymbolicNode::concat(&[left, right], -1)?;
    let model = FunctionalModel::new(&[a, b], &[pair, total])?;
    assert_eq!(model.count_params(), 9);
    let out = model.predict(&[Tensor::ones([1, 2]), Tensor::zeros([1, 2])])?;
    assert_eq!(out[0].dims(), &[1, 6]);
    assert_eq!(out[1].dims(), &[1, 3]);
    Ok(())
}
```

### Quy ước khi dùng API

- `Input` mô tả một mẫu. Tensor lúc chạy có thêm trục batch ở đầu. Tất cả đầu vào phải có cùng số mẫu.
- Trong Python, khai báo một nút cho một tensor, hoặc danh sách nút cho danh sách tensor. Kể cả danh sách chỉ có một phần tử, giữ cùng cấu trúc khi truyền dữ liệu và nhãn.
- Đồ thị kiểm tra đầu vào trùng, thiếu hoặc không được sử dụng lúc khởi tạo. Kích thước được kiểm tra lúc chạy. Nút dùng lại ở nhiều nhánh chỉ chạy một lần trong mỗi lượt forward.
- `Add` yêu cầu kích thước giống nhau. `concat` yêu cầu cùng dtype và cùng kích thước ngoài trục ghép. Trục âm tính từ cuối. Chọn trục đặc trưng khi huấn luyện để giữ nguyên số mẫu.
- Với nhiều đầu ra, `fit` áp dụng cùng hàm loss cho từng cặp dự đoán và nhãn rồi cộng các loss. Để đặt trọng số riêng, dùng `GradientTape` và tính loss tùy chỉnh.
- `save_weights` và `load_weights` lưu biến học được theo thứ tự duyệt đồ thị. Cần dựng lại cùng kiến trúc và thứ tự đầu ra. File JSON phiên bản 1 chỉ lưu giá trị dạng f32, không chứa trạng thái optimizer. Khi nạp, toàn bộ số biến, shape và dtype được kiểm tra trước lần gán đầu tiên.
- Trong Python, mỗi lần gọi `fit` tạo optimizer mới. Để giữ momentum giữa các epoch, truyền tổng số epoch trong cùng một lần gọi.

## 4. Nạp trước batch và ghi log

`FitOptions` của Rust nhận `prefetch: usize` và `log_dir: Option<&Path>`. Với `Sequential` trong Rust, dùng `Model::fit(&model, &[x], &[y], &loss, &mut opt, options)` nếu cần hai tùy chọn này. API `Sequential::fit` cũ vẫn dùng được. Cả hai loại mô hình Python nhận trực tiếp `prefetch` và `log_dir` trong `fit`.

Khi `prefetch=0`, luồng huấn luyện tự lấy batch. Với giá trị dương và ít nhất hai batch, luồng nền chuẩn bị dữ liệu theo danh sách chỉ số chung đã xáo trộn. Hàng đợi chứa tối đa số batch đã cấu hình, ngoài batch đang xử lý và batch luồng nền đang chuẩn bị. Khi có lỗi, hàng đợi đóng và luồng nền kết thúc trước khi hàm trả về. Dữ liệu gốc và danh sách chỉ số vẫn nằm trong RAM.

Loss của epoch là tổng các loss trung bình từng batch nhân với số mẫu tương ứng, chia cho tổng số mẫu. Cách tính này giữ đúng tỷ trọng khi batch cuối ngắn hơn. `SummaryWriter` ghi scalar vào TFRecord và flush cuối mỗi epoch. Có thể dùng trực tiếp `SummaryWriter::new(dir)`, `scalar(tag, value, step)` và `flush()` trong vòng huấn luyện riêng.

## 5. Kiểm chứng và phạm vi còn lại

- Các test trong [integration_tests.rs](../crates/tf-rs/tests/integration_tests.rs) so sánh gradient của đầu vào và kernel với sai phân trung tâm, bước 0,001 và sai số tuyệt đối tối đa 0,005. Test khác kiểm tra đạo hàm bậc hai qua cắt, đảo chiều và ghép lặp một tensor.
- [Test Python](../crates/tf-python/tests/test_tensorflow_rs.py) so sánh các giá trị TensorBoard với lịch sử do `fit` trả về khi môi trường có cài TensorBoard.
- Phạm vi hiện tại gồm đồ thị Functional, batch từ tensor trong RAM và scalar TensorBoard. Các mục tiếp theo của [Milestone 3](03-milestone-guides.md) gồm Embedding, attention, BatchNormalization, pipeline đọc dữ liệu từ nguồn ngoài, callback và mixed precision.
