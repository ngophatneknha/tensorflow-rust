# Huấn luyện Transformer trên GPU bằng Rust

`tf-train-transformer` huấn luyện decoder dự đoán token tiếp theo trên một
thiết bị WGPU. Rust quản lý mô hình và hàng đợi lệnh. Các kernel WGSL
được nhúng khi biên dịch. Bạn cần driver đồ họa tương thích. Quá trình
biên dịch và chạy chương trình này không cần Python hay CUDA Toolkit.

## Chạy thử trên Windows

Nếu đã tải gói `tf-accelerate-Windows-X64`, mở PowerShell trong thư mục
giải nén và bỏ qua hai dòng đầu.

```powershell
cargo build --release --locked -p tf-rs --features wgpu --bin tf-accelerate --bin tf-train-transformer
Set-Location target/release
./tf-accelerate --list
./tf-train-transformer --gpu 0 --precision fp16 --steps 30 --save first.json
./tf-train-transformer --gpu 0 --resume first.json --demo --steps 30 --save second.json --prompt "Sáng nay"
```

Đổi số sau `--gpu` theo danh sách thiết bị hiện tại. Cùng một GPU có thể
xuất hiện qua nhiều API. Dùng tên tệp mới khi lưu. Lệnh thứ hai tiếp tục
đến bước 60, gồm 30 bước đã lưu và 30 bước bổ sung. `--prompt` dùng KV cache và chọn token trên GPU.
Xem [giai đoạn 9](15-gpu-inference.md) để dùng FP16 trực tiếp, lượng tử
hóa khi suy luận và tính lại các khối khi lan truyền ngược.

## Dữ liệu của bạn

```sh
./tf-train-transformer --train corpus.txt --precision bf16 --steps 100 --save corpus-100.json
./tf-train-transformer --train corpus.txt --resume corpus-100.json --steps 50 --save corpus-150.json
```

Mỗi dòng UTF-8 khác rỗng là một tài liệu. Rust học BPE trên CPU, thêm BOS
và EOS, chia cửa sổ 64 token rồi ghép tối đa 8 cửa sổ mỗi batch. Các hàng
ngắn có PAD ở cuối. PAD trong nhãn không đóng góp vào loss hoặc gradient.
Mỗi bước dùng một batch theo thứ tự vòng tròn. CLI tải trước tất cả
batch lên GPU, vì vậy hãy dùng tập nhỏ vừa bộ nhớ. Khi dùng API Rust,
bạn có thể tải từng batch và theo dõi số byte truyền qua `session.stats()`.

`first_batch_initial` và `first_batch_final` đo cùng batch đầu tiên trước
và sau khi huấn luyện. Sáu câu mẫu chỉ giúp kiểm tra chương trình.
Để đánh giá khả năng khái quát, hãy chuẩn bị tập riêng và mã hóa bằng
`trainer.tokenizer()`. Dùng `trainer.loss` và tính trung bình có trọng số
theo số nhãn khác PAD của mỗi batch.

## API Rust

Bật feature `wgpu` của `tf-rs` trong Cargo.toml.

```rust
use tf_rs::{keras::*, Device, GpuPrecision, GpuSession, Result};

fn main() -> Result<()> {
    let session = GpuSession::with_pool_limit(Device::Gpu(0), 32 * 1024 * 1024)?;
    let text = "Gió nhẹ qua đồi.\nMây trắng bay qua đồi.";
    let bpe = BpeTokenizer::train(text, 64, 1)?;
    let cfg = DecoderConfig {
        vocab_size: bpe.vocab_size(), width: 24, heads: 3,
        depth: 2, ff_width: 48, max_seq_len: 64,
    };
    let mut trainer = GpuLanguageTrainer::new(
        &session, bpe, cfg, GpuPrecision::BF16, GpuOptimizer::adamw(0.01, 0.01)?,
    )?;
    let batches = TokenBatch::from_text(trainer.tokenizer(), text, 64, 8)?;
    let batch = trainer.upload(&batches[0])?;
    let before = session.stats();
    for _ in 0..10 {
        trainer.train_step(&batch)?;
    }
    session.synchronize()?;
    let after = session.stats();
    assert_eq!(before.uploads, after.uploads);
    assert_eq!(before.readbacks, after.readbacks);
    println!("{:?}", session.pool_stats());
    trainer.save("decoder.json")?;
    let restored = GpuLanguageTrainer::load(&session, "decoder.json")?;
    assert_eq!(restored.step(), 10);
    Ok(())
}
```

## Dữ liệu đi đâu trong một bước huấn luyện?

1. `GpuTokenBatch` giữ ID đã kiểm tra trên thiết bị. Embedding lấy hàng
   theo ID. Chiều ngược cộng mọi lần xuất hiện của cùng một ID theo thứ
   tự cố định. Cách cộng này tránh xung đột ghi và có chi phí tăng theo
   tích của kích thước bảng với số token.
2. Mỗi khối áp dụng RMSNorm với epsilon 1e-5, chiếu Q/K/V, tách đầu
   và xoay RoPE trên Q và K. Flash Attention nhân quả chỉ nhìn thấy các
   vị trí trước và hiện tại. Mỗi đầu phải có chiều chẵn, tối đa 128.
   Sau phép chiếu đầu ra và cộng dư là RMSNorm, SwiGLU và cộng dư lần hai.
3. RMSNorm cuối và bảng embedding chuyển vị cho logits. Cross-entropy
   trừ giá trị lớn nhất trước khi tính hàm mũ và chia cho số nhãn hợp lệ.
   `GpuTape` cộng cả hai đường gradient của bảng embedding.
4. AdamW hoặc SGD cập nhật trọng số và các trạng thái trên GPU. Mỗi bước
   trả về loss trước cập nhật dưới dạng tensor GPU. Gọi `download()` khi
   muốn đọc. CPU điều phối lệnh và tính hệ số vô hướng cho optimizer.
   Bộ đếm truyền tensor tách riêng các mô tả lệnh trong `descriptor_bytes`.

### Bộ nhớ và độ chính xác

- `GpuSession::new` giữ tối đa 64 MiB buffer rảnh theo kích thước chính xác.
  Giới hạn này không bao gồm tensor đang sống, vùng đệm đọc về, descriptor
  và bộ nhớ nội bộ của driver. Truyền 0 cho `with_pool_limit` để tắt.
  `trim_pool()` bỏ các buffer rảnh. Việc clone hoặc reshape giữ buffer
  cho đến khi tham chiếu cuối cùng được thả. Lệnh xóa vùng nhớ dùng lại
  được xếp sau các lệnh đọc trước đó trong cùng phiên.
- `f32` giữ nguyên toán hạng. Với `fp16` và `bf16`, mỗi ma trận chiếu có
  N phần tử được đóng gói trong `4 * ceil(N/2)` byte. Phép làm tròn chọn
  giá trị gần nhất và ưu tiên số chẵn khi cách đều. Kernel MatMul đọc
  trực tiếp dạng đóng gói ở cả hai chiều. Gradient đi qua bước làm tròn
  theo ước lượng đạo hàm bằng 1.
- Với ba chế độ trên, phép nhân, cộng dồn, attention, gradient, trọng số gốc và trạng thái
  optimizer dùng FP32. Đây là chế độ lưu toán hạng hỗn hợp. Tổng VRAM
  còn phụ thuộc vào tensor FP32, bản đóng gói và vùng nhớ rảnh. Không có
  cam kết tăng tốc phần cứng FP16 hay giảm một nửa tổng VRAM. FP16 có
  thể tràn nếu trị tuyệt đối vượt miền biểu diễn. Khi loss không hữu hạn,
  thử FP32 hoặc BF16 và giảm learning rate qua API Rust.

### Khôi phục

Định dạng JSON `tf-rs/gpu-decoder/1` lưu cấu hình, các cặp ghép BPE, độ
chính xác, tên, hình dạng, trọng số, quy tắc cập nhật, bước và trạng thái
optimizer. Lưu cần đọc dữ liệu về RAM và thay thế tệp qua tệp tạm.
Giới hạn tệp 128 MiB. Trình đọc kiểm tra cấu trúc, kích thước, giá trị
hữu hạn và moment bậc hai trước khi tải lên GPU. Tệp của `tf-text`
dùng định dạng riêng.

Để lặp lại đúng đường huấn luyện, giữ nguyên dữ liệu, thứ tự, cách chia
batch và thiết bị. Checkpoint không chứa corpus. Khi chuyển thiết bị,
sai khác số học của driver có thể làm các bước tiếp theo khác nhau.

## Kiểm tra

```powershell
$env:TF_REQUIRE_WGPU = "1"
$env:TF_ALL_ADAPTERS = "1"
cargo test --release --locked -p tf-rs --features wgpu --test gpu_transformer -- --nocapture --test-threads=1
```

Bộ kiểm thử so sánh decoder hai tầng với bản CPU dùng attention đặc,
kiểm tra ảnh hưởng của token tương lai, sai phân trung tâm f64 cho
RMSNorm, RoPE và SiLU, các mã FP16 hữu hạn, phép chiếu kích thước lẻ
và gradient khi chuyển vị. Các bài kiểm tra huấn luyện theo dõi số
lần cấp phát, số lần truyền tensor, mức giảm loss và đối chiếu từng byte
checkpoint khi chạy 15 bước liên tục với 12 bước rồi nạp lại và chạy 3 bước.
