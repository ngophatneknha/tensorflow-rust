# Huấn luyện với tensor lưu trên GPU

`tf-train-gpu` chạy lượt tính tiến, tính đạo hàm bậc nhất và cập nhật tham
số bằng WGPU. Rust điều phối, lưu cấu trúc đồ thị và mã hóa lệnh. Các
shader WGSL được nhúng khi biên dịch. Không cần cài Python, CUDA Toolkit
hoặc TensorFlow.

## Chạy chương trình

Giải nén gói `tf-accelerate` từ CI. Trong PowerShell, chạy các lệnh sau.

```powershell
.\tf-accelerate.exe --list
.\tf-train-gpu.exe --gpu 0 --optimizer adamw --steps 100
.\tf-train-gpu.exe --gpu 0 --optimizer adamw --steps 100 --unfused
.\tf-train-gpu.exe --gpu 0 --optimizer sgd --steps 100
```

Chọn chỉ số phù hợp theo danh sách. Cùng một card có thể xuất hiện qua
cả Vulkan và DirectX 12. `software=true` cho biết WGPU nhận diện bộ điều
hợp phần mềm. GPU tích hợp có thể chia sẻ RAM với CPU. Việc dùng bộ đệm
GPU không đảm bảo mọi byte nằm trong VRAM vật lý riêng.

Trên Linux hoặc macOS dùng `./tf-train-gpu`. Để tự biên dịch, chạy ở
thư mục gốc rồi tìm tệp thực thi trong `target/release`.

```sh
cargo build --release --locked -p tf-rs --features wgpu --bin tf-accelerate --bin tf-train-gpu
```

## Đọc kết quả

Bài mẫu dùng seed 42 sinh hai đặc trưng a, b trong khoảng từ −1 đến 1.
Mục tiêu là 0,8a − 0,4b + 0,6|a+b| − 0,2. Mạng có hai đầu vào, một lớp
ẩn ReLU 16 nút và một đầu ra tuyến tính. Mỗi bước dùng đủ 257 mẫu huấn
luyện. 113 mẫu kiểm tra lấy từ phần tiếp theo của cùng dòng số ngẫu nhiên
và không tham gia tính gradient cập nhật.

| Trường | Cách hiểu |
| --- | --- |
| `initial_mse`, `train_mse` | MSE huấn luyện trước và sau các bước cập nhật |
| `initial_test_mse`, `test_mse` | MSE trên tập giữ lại |
| `update_uploads`, `update_readbacks` | Số lần truyền **tensor** qua API trong vòng cập nhật, dự kiến đều bằng 0 |
| `descriptor_bytes` | Số byte mô tả kernel, kích thước, hệ số học và hệ số hiệu chỉnh do Rust gửi |
| `dispatches`, `submissions` | Lượt gọi kernel và số đợt gửi lệnh trong vòng cập nhật |
| `elapsed_ms` | Thời gian vòng cập nhật tính cả chờ hàng đợi, không gồm nạp dữ liệu và đánh giá |
| `metric_read_bytes` | Bốn số f32 đọc về sau cùng, tổng cộng 16 byte |

Bộ đếm đo các lệnh do phiên tạo ra. Chúng không đo toàn bộ lưu lượng
PCIe hay các lần di chuyển trang nhớ bên trong trình điều khiển. Dùng
cùng seed, số bước và thiết bị trước khi so sánh với `--unfused`.
Phép gộp giảm số lần gọi kernel. Thời gian thực tế phụ thuộc thiết bị.

## Ví dụ Rust

Bật tính năng `wgpu` của crate `tf-rs`. Ví dụ sau học hàm y = 2x + 1.
Mỗi bước tạo tape mới. Kết quả được đọc về sau vòng lặp.

```rust
use tf_rs::{Device, GpuOptimizer, GpuSession, GpuTape, Result, Tensor};

fn main() -> Result<()> {
    let gpu = GpuSession::new(Device::Gpu(0))?;
    let x = gpu.upload(&Tensor::from_vec(vec![-1., 0., 1.], [3, 1])?)?;
    let y = gpu.upload(&Tensor::from_vec(vec![-1., 1., 3.], [3, 1])?)?;
    let mut params = [gpu.zeros([1, 1])?, gpu.zeros([1])?];
    let mut opt = GpuOptimizer::sgd(0.1, 0.0, 0.0)?;
    for _ in 0..100 {
        let mut tape = GpuTape::new();
        let prediction = tape.dense(&x, &params[0], &params[1], false)?;
        let loss = tape.mse(&prediction, &y)?;
        let grads = tape.backward(&loss)?;
        opt.apply(&mut params, &grads)?;
    }
    gpu.synchronize()?;
    assert_eq!(gpu.stats().readbacks, 0);
    let w = params[0].download()?.to_vec()?[0];
    let b = params[1].download()?.to_vec()?[0];
    assert!((w - 2.).abs() < 0.001 && (b - 1.).abs() < 0.001);
    Ok(())
}
```

## Bộ nhớ, tự động vi phân và phép gộp

- `GpuTensor` là tensor f32 liên tục, có ít nhất một phần tử. Khi tải
  một view không liên tục lên, Rust sắp xếp dữ liệu theo thứ tự hàng.
  Clone dùng chung buffer và ID. Reshape dùng chung buffer, có ID mới
  để ghi nhận cạnh trong đồ thị. Không trộn tensor thuộc các phiên khác nhau.
- `GpuSession` gom tối đa 64 dispatch trước khi gửi. Gọi `synchronize()`
  để đợi mà không đọc dữ liệu hoặc `download()` để lấy tensor CPU.
  Bộ đệm trung gian được cấp phát cho từng kết quả. Khi giữ bản sao cũ,
  bạn cũng giữ bộ đệm cũ.
- `GpuTape` ghi thao tác gọi qua tape, duyệt ngược một lần và cộng gradient
  của các nhánh dùng chung đầu vào. `backward` dùng cho đầu ra một phần tử.
  `backward_with` cần tensor gradient đầu ra cùng phiên và cùng kích thước.
  Các phép gọi trực tiếp trên `GpuTensor` không được tape ghi tự động.
- Hỗ trợ cộng, trừ, nhân cùng kích thước, nhân hệ số, trung bình, MSE,
  ReLU, reshape, bias theo cột, MatMul 2D và dense. Với `dense`, một
  kernel thực hiện nhân ma trận, cộng bias và tùy chọn ReLU. Gradient dùng
  cờ chuyển vị để tránh tạo bản sao của ma trận chuyển vị.
- Flash Attention dùng `[B,H,T,D]`, D từ 1 đến 128. Mặt nạ nhân quả căn
  phải để hỗ trợ tiền tố. Lượt ngược có hai kernel. Kernel thứ nhất tính
  dQ và lưu ba số cho mỗi hàng gồm cực đại điểm, tổng trọng số và tích vô
  hướng giữa đầu ra và gradient đầu ra. Kernel thứ hai tái tính xác suất
  để tạo dK và dV. Mỗi hàng khóa có một luồng ghi kết quả riêng.
- SGD có momentum và L2. AdamW tách riêng suy giảm trọng số, mặc định
  beta1 = 0,9, beta2 = 0,999 và epsilon = 1e-7. Có thể truyền `UpdateRule`
  cho `GpuOptimizer::new` để thay đổi cấu hình. Rust tính hệ số hiệu chỉnh
  theo số bước. Mỗi tham số được cập nhật cùng trạng thái trong một
  dispatch. `apply` thay phần tử trong danh sách bằng phiên bản mới.
  Giữ nguyên thứ tự khi gọi tiếp, tránh dùng bản clone cũ hoặc gradient cũ.
- Đường chạy này hỗ trợ đạo hàm bậc nhất trên tập phép toán nêu trên.
  `tf-text` và API `Tensor` cũ vẫn dùng cơ chế ở [giai đoạn 6](12-acceleration.md).
  Xem [giai đoạn 8](14-gpu-transformer.md) để huấn luyện decoder trên
  GPU, lưu và khôi phục cả mô hình lẫn optimizer.

## Kiểm định

```powershell
$env:TF_REQUIRE_WGPU = "1"
$env:TF_ALL_ADAPTERS = "1"
cargo test --release --locked -p tf-core -p tf-rs --features wgpu --test resident -- --nocapture --test-threads=1
```

Các kiểm thử gồm kiểm tra storage, clone, lỗi khác phiên, gradient qua
nhánh dùng chung, đối chiếu sai phân trung tâm với hàm tham chiếu f64,
đối chiếu SGD và AdamW trong 12 bước, kiểm tra gradient attention nhiều
đầu và huấn luyện Q/K/V để học trung bình tiền tố. Chế độ yêu cầu WGPU
báo lỗi nếu thiếu bộ điều hợp. Khi bỏ biến này, máy không hỗ trợ WGPU
có thể chạy phần kiểm thử không cần thiết bị.
