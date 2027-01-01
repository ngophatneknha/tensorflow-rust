# Suy luận trên GPU và tiết kiệm bộ nhớ khi huấn luyện

Giai đoạn 9 dùng cùng mô hình decoder và định dạng checkpoint của
[giai đoạn 8](14-gpu-transformer.md). Chương trình chạy bằng Rust và
kernel WGSL nhúng qua WGPU. Bạn cần driver tương thích trên máy.
Không cần cài Python, TensorFlow hay CUDA Toolkit.

## Từ mã nguồn đến câu đầu tiên

Trong thư mục gốc của kho, mở PowerShell và chạy hai dòng đầu để biên dịch.
Nếu đã giải nén gói `tf-accelerate`, mở terminal trong thư mục đó rồi chạy
từ dòng thứ ba.

```powershell
cargo build --release --locked -p tf-rs --features wgpu --bins
Set-Location target/release
./tf-accelerate --list
./tf-train-transformer --gpu 0 --steps 30 --checkpoint-blocks --save gpu.json
./tf-generate-gpu --gpu 0 --load gpu.json --prompt "Sáng nay"
./tf-generate-gpu --load gpu.json --quantize int8 --prompt "Mùa"
./tf-generate-gpu --load gpu.json --quantize int4 --prompt "Mùa"
./tf-generate-gpu --load gpu.json --prompt "Mùa" --temperature 0.8 --top-k 16 --top-p 0.9 --seed 42 --max-new-tokens 20
```

`tf-generate-gpu` đọc checkpoint do `tf-train-transformer` tạo ra, kể cả
tệp từ giai đoạn 8. Tệp `demo.json` của `tf-text` dùng định dạng khác.
Tệp đầu ra của lệnh huấn luyện phải có tên mới. Dùng `--train corpus.txt`
để thay sáu câu mẫu bằng dữ liệu UTF-8 của bạn, một tài liệu mỗi dòng.

Văn bản đi ra stdout. Thống kê bộ nhớ và truyền dữ liệu đi ra stderr.
Mặc định chọn token có điểm cao nhất. Tăng temperature để lấy mẫu.
Top-k giữ tối đa k ứng viên, giá trị 0 giữ tất cả. Top-p giữ tiền tố ngắn
nhất theo thứ tự xác suất giảm dần đạt ngưỡng yêu cầu. Các token cùng
điểm ưu tiên ID nhỏ hơn. Cùng seed cho phép lặp lại trên cùng cấu hình.
Khác biệt làm tròn giữa các driver có thể thay đổi văn bản sinh ra.

## Độ chính xác

| Lựa chọn | Toán hạng của phép chiếu | Phép tính |
| --- | --- | --- |
| `--precision f32` | FP32 | FP32 |
| `--precision fp16` | Hai số FP16 mỗi từ 32 bit | Mở rộng trước phép nhân FP32 |
| `--precision bf16` | Hai số BF16 mỗi từ 32 bit | Mở rộng trước phép nhân FP32 |
| `--precision native-fp16` | Hai số FP16 mỗi từ 32 bit | Nhân vector f16 trong shader, mở rộng từng tích rồi cộng dồn FP32 |
| `--quantize int8` | Bốn hệ số có dấu mỗi từ | Giải lượng tử trong kernel, nhân và cộng FP32 |
| `--quantize int4` | Tám hệ số có dấu mỗi từ | Giải lượng tử trong kernel, nhân và cộng FP32 |

Chọn `native-fp16` khi `tf-accelerate --list` báo `shader_f16=true` ở
đúng chỉ số GPU. Thiết bị thiếu tính năng sẽ trả lỗi. Hỗ trợ f16 của
trình biên dịch shader không đảm bảo sử dụng Tensor Core hay tăng tốc.
Tích FP16 có thể tràn hoặc mất các giá trị rất nhỏ. Attention, chuẩn hóa,
trọng số gốc và trạng thái optimizer vẫn dùng FP32. Trong lan truyền ngược,
phép nhân với gradient FP32 dùng kernel FP32 và toán hạng thuận đã làm tròn.

```sh
./tf-train-transformer --gpu 0 --precision native-fp16 --steps 30 --save half.json
./tf-generate-gpu --load half.json --precision f32 --prompt "Sáng nay"
```

Lệnh thứ hai chọn lại độ chính xác khi suy luận, hữu ích khi chuyển tệp
sang GPU khác. API `GpuLanguageTrainer::load_with_precision` cũng cho phép
chọn rõ chế độ mới. Khi tiếp tục huấn luyện từ CLI, `--resume` giữ chế độ đã lưu.

## KV cache và chọn token

`trainer.decoder(None)` tạo một bản mô hình cố định. Sau đó có thể thả
trainer và các trạng thái optimizer. Mỗi lần gọi `decoder.start(capacity)`
tạo một luồng độc lập. Các bước sau chỉ ghi thêm K và V của token mới.
Chỉ số RoPE tiếp tục từ chiều dài tiền tố. Flash Attention đọc phần đã
ghi, dùng mặt nạ nhân quả cho từng hàng kể cả khi thêm nhiều token.

```rust
use tf_rs::{keras::*, Device, GpuSession, Quantization, Result};

fn main() -> Result<()> {
    let session = GpuSession::new(Device::Gpu(0))?;
    let trainer = GpuLanguageTrainer::load(&session, "gpu.json")?;
    let prompt = trainer.tokenizer().encode("Sáng nay");
    let model = trainer.decoder(Some(Quantization::Int8))?;
    drop(trainer);
    session.trim_pool();
    let mut state = model.start(64)?;
    let _ = state.append(&[BpeTokenizer::BOS])?;
    let logits = state.append(&prompt)?;
    assert_eq!(state.position(), 1 + prompt.len());
    println!("{:?}", logits.dims());
    state.reset();
    drop(state);
    let suffix = model.generate("Sáng nay", Sampling::default())?;
    println!("Sáng nay{suffix}");
    Ok(())
}
```

Cache FP32 của một chuỗi chiếm `2 × depth × capacity × width × 4` byte
cho K và V. `reset()` đặt lại chiều dài về 0. Dữ liệu cũ không thuộc
tiền tố mới. Dùng một state riêng cho từng yêu cầu. Các state luôn gắn
với bản mô hình đã tạo ra chúng.

Khi dùng `generate`, Rust mã hóa prompt, chuẩn bị bảng chuyển trạng thái
UTF-8 và cấp số ngẫu nhiên có seed trong mô tả lệnh. GPU lọc token,
chọn token, ghi lịch sử rồi dùng ID đã chọn cho bước sau. Một lần đọc
cuối trả về các ID và trạng thái lọc để Rust giải mã. Với ngân sách
dương, có hai lần tải tensor ban đầu. Mô tả lệnh được đếm riêng. Sau EOS,
các vị trí còn lại bị che nhưng các lệnh đã xếp hàng vẫn thực thi.
Giới hạn hiện tại là một chuỗi mỗi cache và tối đa 1.024 mục từ vựng
cho bộ chọn token trên GPU. Ngân sách tự thu ngắn khi hết ngữ cảnh.

## Lượng tử hóa trọng số

Mỗi kênh đầu ra có một hệ số FP32 bằng trị tuyệt đối lớn nhất chia cho
127 hoặc 7. Kênh toàn số 0 được lưu với hệ số 0. Các giá trị được làm tròn
và chặn trong miền đối xứng. Kênh có chiều lẻ được đệm đến hết từ 32 bit.
Với ma trận đầu vào K, đầu ra N và b bit mỗi hệ số, số byte là
`4 × N × (1 + ceil(K / (32 / b)))`. Hệ số cũng được tính trong số này.

Bảng embedding chia sẻ trọng số với phép chiếu đầu ra. Kernel đọc trực
tiếp các hệ số đã đóng gói ở cả hai đường. Lớp chuẩn hóa vẫn dùng FP32.
Chế độ float lưu trữ hỗn hợp còn giữ bảng embedding gốc cho bước tra ID.
`weight_bytes` đo bộ đệm trọng số của decoder, không gồm cache, kích hoạt,
optimizer hay bộ nhớ của driver. CLI nạp checkpoint đầy đủ rồi mới lượng
tử hóa trên GPU. Cần đủ bộ nhớ cho bước chuyển đổi. Tệp gốc giữ nguyên.
Hãy so sánh đầu ra và chất lượng trên dữ liệu của bạn trước khi dùng INT4.

## Tính lại kích hoạt khi huấn luyện

`--checkpoint-blocks` hoặc `trainer.set_gradient_checkpointing(true)`
giữ biên của mỗi khối decoder và chạy lại phần bên trong khi cần gradient.
Đây là tùy chọn cho từng lần chạy, độc lập với tệp lưu bằng `--save`.
Với `GpuTape::checkpoint`, truyền mọi đầu vào khả vi một cách tường minh
và dùng hàm xác định để hai lần thực thi nhất quán.

Đọc `peak_live_bytes` cùng `dispatches` để đánh giá chi phí. Đỉnh này tính
các buffer tensor đang được giữ, chỉ tính một lần khi có nhiều view,
loại trừ vùng nhớ rảnh trong pool, descriptor và vùng riêng của driver.
Số lệnh tăng vì phải chạy lại phép tính. Mức tiết kiệm tùy vào kích thước
mô hình và batch.

## Chạy kiểm định

```powershell
$env:TF_REQUIRE_WGPU = "1"
$env:TF_ALL_ADAPTERS = "1"
cargo test --release --locked -p tf-nn --features wgpu --lib gpu_transformer
cargo test --release --locked -p tf-rs --features wgpu --test gpu_inference -- --nocapture --test-threads=1
```

Kiểm thử phân biệt tích FP16 với tích FP32, đối chiếu cách đóng gói và
phép chiếu với Rust trên CPU, so sánh logits từng đoạn với toàn chuỗi,
kiểm tra chuyển trạng thái UTF-8, lọc xác suất, EOS, giới hạn bộ nhớ,
gradient qua đầu vào dùng chung và tính lại kích hoạt trên bốn tầng.
