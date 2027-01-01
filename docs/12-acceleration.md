# Tăng tốc MatMul và Flash Attention

Gói `tf-accelerate` gồm các chương trình chạy độc lập, một mô hình mẫu
và tập câu kiểm tra. Mã ứng dụng, tính toán CPU và phần điều phối WGPU
đều dùng Rust. Hai shader WGSL được nhúng trong chương trình khi biên
dịch. Máy chạy GPU cần trình điều khiển đồ họa. Không cần cài Python,
CUDA Toolkit hoặc TensorFlow.

## Thử trên Windows

Giải nén gói `tf-accelerate` từ CI rồi mở PowerShell tại thư mục có
`demo.json`. Chạy hai lệnh đầu để xem thiết bị và đo CPU.

```powershell
.\tf-accelerate.exe --list
.\tf-accelerate.exe --size 512 --runs 9
.\tf-text.exe --device cpu --load demo.json --prompt "Sáng nay"
```

Nếu danh sách có `/GPU:0`, tiếp tục với các lệnh dưới. Thay 0 bằng chỉ
số thiết bị mong muốn. Chỉ số có thể thay đổi theo trình điều khiển.

```powershell
.\tf-accelerate.exe --gpu 0 --size 512 --runs 9
.\tf-text.exe --device gpu:0 --load demo.json --prompt "Sáng nay"
.\tf-text.exe --device gpu:0 --demo --steps 60 --save garden.json
.\tf-text.exe --device cpu --load garden.json --eval text-eval.txt --prompt "Đêm nay"
```

Trên Linux hoặc macOS, dùng `./tf-accelerate` và `./tf-text`. Từ mã
nguồn, chạy `cargo build --release --locked -p tf-rs --features wgpu --bins`
và tìm chương trình trong `target/release`. Bỏ `--features wgpu` nếu
chỉ dùng CPU. Lần biên dịch đầu cần tải phụ thuộc.

## Chọn cách thực thi

Phần này mô tả đường chạy `tf-text`. Xem thêm [huấn luyện trên GPU](13-gpu-training.md) để giữ tensor và tính gradient trên thiết bị với `tf-train-gpu`.

| `tf-text --device` | Phép chiếu tuyến tính và attention | Phần còn lại |
| --- | --- | --- |
| `dense` (mặc định) | MatMul CPU tự chọn SIMD, attention đầy đủ | CPU |
| `cpu` | MatMul CPU, Flash Attention theo khối | CPU |
| `gpu:N` | MatMul và Flash Attention trên thiết bị WGPU thứ N ở lượt tính tiến | CPU, gồm RoPE, RMSNorm, SwiGLU, gradient và AdamW |

Tensor và KV cache nằm trong RAM. Backend giữ lại thiết bị, hàng đợi và
pipeline. Mỗi lần gọi GPU đều cấp phát bộ đệm, tải đầu vào và đọc kết quả
về máy. Đây là chi phí đáng kể khi sinh từng token hoặc khi ma trận nhỏ.
Việc chọn thiết bị không thay đổi định dạng checkpoint giai đoạn 5.

Một card có thể xuất hiện nhiều lần qua Vulkan và DirectX 12. WGPU cũng hỗ
trợ Metal trên macOS. `software=true` biểu thị bộ điều hợp CPU do WGPU
nhận diện, ví dụ Vulkan phần mềm dùng trong CI Linux. Bản này loại bộ
điều hợp CPU qua DirectX 12 vì đã quan sát sai kết quả MatMul theo lô
trên Microsoft Basic Render Driver. Nếu chỉ số không có trong danh sách
hoặc yêu cầu vượt giới hạn thiết bị, chương trình trả lỗi. Chọn `cpu`
để chạy trên CPU.

## API Rust

```rust
use tf_rs::{flash_attention, Device, Result, Tensor};

fn main() -> Result<()> {
    let device = Device::Cpu;
    let a = Tensor::ones([2, 3]);
    let b = Tensor::ones([3, 5]);
    let product = a.matmul_on(&b, device)?;
    assert_eq!(product.to_vec()?, vec![3.0; 10]);

    let q = Tensor::ones([1, 2, 4, 8]);
    let k = Tensor::ones([1, 2, 7, 8]);
    let v = Tensor::ones([1, 2, 7, 8]);
    let output = flash_attention(&q, &k, &v, true, device)?;
    assert_eq!(output.dims(), [1, 2, 4, 8]);
    Ok(())
}
```

Với tính năng `wgpu`, xem `tf_rs::gpu_adapters()` rồi dùng
`Device::Gpu(index)`. Gọi `set_acceleration(Some(device))` trên
`LanguageTrainer` hoặc `DecoderOnlyTransformer` để chọn đường tính theo
khối. Truyền `None` để khôi phục attention đầy đủ. Dùng
`TrackedTensor::flash_attention` cho gradient bậc nhất. Khi cần đạo hàm
bậc cao, dùng các phép toán attention đầy đủ.

## Kiểm tra thuật toán

### MatMul

CPU chọn độ rộng SIMD lúc chạy bằng `pulp`. Mỗi khối cập nhật bốn hàng
và hai vector cột, giữ thứ tự cộng trên chiều K. Với M và N từ 128 và B
từ 524.288 phần tử, CPU sắp lại các cột đầy đủ thành từng dải liên tiếp.
Việc này tốn thêm gần bằng kích thước B cho mỗi tích lớn đang xử lý.
Phần dư và tích nhỏ dùng vòng lặp đơn giản. GPU chia ô 16 × 16, dùng
bộ nhớ chung trong nhóm và điền 0 ngoài biên. Các chiều lô đầu vào được
broadcast bằng độ lệch riêng của từng ma trận.

### Flash Attention

Đầu vào f32 có dạng `[B,H,T,D]`. K và V phải có cùng kích thước.
Query có thể ngắn hơn chuỗi khóa. Với chế độ nhân quả, query thứ i
chỉ thấy khóa đến hết vị trí `T_k - T_q + i`, tính từ 0. GPU hỗ trợ
D từ 1 đến 128. Phiên bản này hỗ trợ attention đầy đủ hoặc nhân quả,
không nhận mặt nạ tùy ý hay dropout.

CPU xử lý từng hàng theo khối 32 khóa. GPU xử lý ô 8 query × 8 khóa.
Mỗi hàng duy trì điểm cực đại, tổng trọng số và tổng vector có trọng số.
Khi cực đại tăng từ m lên m', nhân hai tổng cũ với exp(m − m') trước khi
cộng phần mới. Chia tổng vector cho tổng trọng số ở cuối hàng. Cách này
tránh lưu bảng điểm kích thước B × H × T_q × T_k. Lượt tính ngược tính
lại xác suất theo từng hàng. Số phép tính vẫn tăng theo tích T_q × T_k.

### Lệnh kiểm thử

```sh
cargo test --locked --workspace
cargo test --release --locked -p tf-nn --test sequence_gradients -- --nocapture
cargo test --release --locked -p tf-core -p tf-rs --features wgpu --test acceleration -- --nocapture --test-threads=1
```

Đặt biến môi trường `TF_REQUIRE_WGPU=1` để kiểm thử thất bại nếu không
có bộ điều hợp. Thêm `TF_ALL_ADAPTERS=1` để chạy các phép đối chiếu
f64 của tf-core trên mọi thiết bị được liệt kê. Kiểm tra tích hợp decoder
dùng thiết bị đầu tiên. Linux CI yêu cầu có bộ điều hợp Vulkan. Các máy
không có bộ điều hợp vẫn kiểm thử CPU và biên dịch WGPU.

## Đọc số đo

`--size N` chọn hai ma trận vuông cạnh N và một đầu attention đầy đủ
dài N, rộng 64. Dữ liệu f32 dùng seed 42. Mỗi phép đo làm nóng hai lần rồi
lấy trung vị của số lần chạy lẻ. Chỉ so sánh cùng kích thước, cấu hình luồng
và bản release. Đặt `RAYON_NUM_THREADS=4` để cố định số luồng Rayon.

- `matmul_ms` và `flash_ms` đo thiết bị được chọn, gồm chờ kết quả và
  truyền dữ liệu. `dense_cpu_ms` luôn đo attention đầy đủ trên CPU.
- `matmul_sample_error` so sánh chín vị trí với tích vô hướng f64.
  `flash_dense_error` so sánh toàn bộ đầu ra với attention CPU thông thường.
- `score_matrix_bytes_avoided` bằng 4 × N², kích thước lý thuyết của một
  bảng điểm f32 cho một đầu. Chỉ số này không đo mức sử dụng RAM hoặc VRAM cực đại.
- Không suy rộng từ thời gian một kernel sang thời gian huấn luyện toàn mô hình.
