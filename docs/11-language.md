# Huấn luyện và sinh văn bản trên CPU bằng Rust

Hướng dẫn dưới đây dùng chế độ mặc định `dense`. Xem thêm
[SIMD và WGPU](12-acceleration.md) để chạy Flash Attention trên CPU
hoặc dùng GPU cho các phép nhân ma trận và attention ở lượt tính tiến.

`tf-text` học cách dự đoán token tiếp theo. Bạn có thể thử ngay với sáu câu
tiếng Việt hoặc tự cung cấp tệp UTF-8. Toàn bộ quá trình từ đọc dữ liệu, học
BPE, tính gradient đến sinh câu dùng Rust. Ví dụ nhỏ này chủ yếu học lại các
câu đã thấy. Chất lượng trên văn bản tự do còn hạn chế.

## Chạy ngay với trọng số mẫu

Giải nén gói CI `tf-text` đúng hệ điều hành và kiến trúc. Mở terminal tại
thư mục có `demo.json`. Trên Windows dùng `.\tf-text.exe` thay cho `./tf-text`.

```sh
./tf-text --load demo.json --prompt "Sáng nay"
./tf-text --load demo.json --prompt "Mùa" --temperature 0.8 --top-k 8 --top-p 0.95 --seed 7
./tf-text --load demo.json --eval text-eval.txt --prompt "Đêm nay"
```

Lệnh đầu dự kiến in `Sáng nay trời xanh và gió nhẹ.` CLI in cả phần đầu
và phần sinh thêm. Hàm Rust `generate` chỉ trả về phần sinh thêm.

## Tự biên dịch và huấn luyện

Từ thư mục gốc của mã nguồn, chạy các lệnh sau. Cargo cần tải các crate
trong lần đầu nếu bộ nhớ đệm chưa có đủ phụ thuộc.

```sh
cargo build --release --locked -p tf-rs --bin tf-text
./target/release/tf-text --eval crates/tf-rs/data/text-eval.txt --save garden.json
./target/release/tf-text --resume garden.json --demo --steps 5 --save garden-65.json
```

Trên Windows, tệp thực thi nằm ở `.\target\release\tf-text.exe`. Nếu muốn
dùng văn bản riêng, hãy tách các câu kiểm tra ra trước khi học BPE. Mỗi dòng
không trống là một tài liệu. Dùng hai tệp khác nhau để đo trên dữ liệu mới.

```sh
./target/release/tf-text --train train.txt --eval test.txt --steps 30 --save first.json
./target/release/tf-text --resume first.json --train train.txt --steps 10 --save second.json
./target/release/tf-text --load second.json --prompt "Hôm nay" --max-new-tokens 24
```

- `--train` học tối đa 256 phép ghép BPE, với tần suất tối thiểu 2 trên
  dữ liệu riêng và 1 cho ví dụ tích hợp. `--eval` dùng lại từ vựng đã học.
- Một bước duyệt toàn bộ dữ liệu theo thứ tự đầu vào, chia thành các lô tối
  đa 8 cửa sổ. Gradient được cộng dồn, chia cho tổng số nhãn hợp lệ rồi cắt
  theo chuẩn L2 toàn cục ở mức 1. AdamW cập nhật một lần với tốc độ học
  0,015 và hệ số suy giảm trọng số 0,01.
- `--save` cần tên tệp mới. JSON phiên bản 1 lưu cấu hình, phép ghép, trọng
  số, bước, tốc độ học, ngưỡng cắt và hai moment AdamW. Giới hạn 128 MiB.
  Chỉ nạp tệp đáng tin cậy. Tệp có thể tiết lộ nội dung dữ liệu huấn luyện.
- `--resume` cần `--train FILE` hoặc `--demo`. Cung cấp lại đúng dữ liệu và
  thứ tự để tiếp tục cùng quá trình. Thay dữ liệu sẽ giữ nguyên bảng BPE.
  `--load` chỉ dùng để đánh giá và sinh văn bản.
- CLI dùng một khối, 3 đầu attention, chiều ẩn 24 và chiều trung gian 48.
  Ngữ cảnh tối đa 64 token tính cả BOS. Mỗi dòng dài được chia thành các
  cửa sổ với một token chung tại ranh giới để giữ đủ cặp đầu vào và nhãn.
  Trạng thái attention bắt đầu lại ở mỗi cửa sổ. Dữ liệu nằm trong RAM.

## Từ văn bản đến token và gradient

BPE tách các cụm chữ và số, giữ một dấu cách đầu cụm nếu có. Dấu câu,
dấu tổ hợp và các khoảng trắng còn lại được giữ nguyên. Token 0–255 biểu
diễn byte, 256 là BOS, 257 là EOS và 258 là PAD. Các phép ghép bắt đầu ở
259. Mỗi bước chọn cặp kề nhau phổ biến nhất, ưu tiên cặp ID nhỏ nhất khi
đồng hạng, rồi ghép từ trái sang phải không chồng lấn. Một token dài tối đa
256 byte. Khi giải mã, ba ID điều khiển được bỏ qua và UTF-8 phải hợp lệ.

`WordPieceTokenizer` là API riêng cho từ vựng có sẵn. Nó tách theo khoảng
trắng, phân biệt hoa thường, ưu tiên tiền tố dài nhất, dùng `##` cho phần
tiếp theo và trả một `[UNK]` cho cả từ nếu thất bại hoặc dài hơn 100 ký tự
Unicode. CLI dùng BPE.

Với chuỗi `BOS a b EOS`, đầu vào là `BOS a b` và nhãn là `a b EOS`.
Đệm bên phải bằng PAD. Mặt nạ nhân quả chỉ cho phép vị trí hiện tại và quá
khứ. `TokenCrossEntropy` tính trung bình âm log xác suất tại các nhãn hợp lệ.
Đặt `ignore_id` bằng `Some(BpeTokenizer::PAD)` khi dùng riêng hàm mất mát.

| Thành phần | Quy ước |
| --- | --- |
| Embedding | ID i64 dạng `[B,T]` thành f32 `[B,T,D]`. Cộng gradient của mọi lần dùng cùng một hàng. |
| RMSNorm | Chuẩn hóa theo chiều cuối với epsilon 1e-5 và hệ số học được. |
| RoPE | Xoay từng cặp tọa độ của query và key theo vị trí tuyệt đối, cơ số 10.000. Chiều mỗi đầu phải chẵn. |
| Attention | Chia tích vô hướng cho căn bậc hai chiều mỗi đầu rồi áp mặt nạ trước softmax. |
| SwiGLU | Nhân từng phần tử của `gate * sigmoid(gate)` với nhánh `up`, sau đó chiếu về D. |
| Đầu ra | Nhân với bảng embedding chuyển vị, trả logits `[B,T,V]`. Bảng chỉ được cập nhật một lần. |

## Dùng API trong chương trình Rust

```rust
use tf_rs::{keras::*, set_global_seed, Result};

fn main() -> Result<()> {
    set_global_seed(42);
    let text = "Mùa thu lá vàng.\nMùa hè trời xanh.";
    let bpe = BpeTokenizer::train(text, 64, 1)?;
    let cfg = DecoderConfig {
        vocab_size: bpe.vocab_size(), width: 16, heads: 2,
        depth: 1, ff_width: 32, max_seq_len: 48,
    };
    let batches = TokenBatch::from_text(&bpe, text, cfg.max_seq_len, 4)?;
    let mut trainer = LanguageTrainer::new(bpe, cfg, 0.015, 1.0)?;
    for _ in 0..60 {
        trainer.train_step(&batches)?;
    }
    let tail = trainer.model().generate(trainer.tokenizer(), "Mùa thu", Sampling::default())?;
    println!("Mùa thu{tail}");
    Ok(())
}
```

## Sinh từng token

Mỗi yêu cầu tạo một KV cache riêng, xử lý phần đầu một lần và chỉ tính
query mới ở các bước tiếp theo. Cache lưu key sau RoPE và value của mỗi
khối. Hiện việc nối cache vẫn sao chép các tensor. Huấn luyện dùng attention
đầy đủ với bộ nhớ tăng theo bình phương chiều dài chuỗi.

`--temperature 0` chọn điểm cao nhất, ưu tiên ID nhỏ hơn khi bằng điểm.
Với nhiệt độ dương, hệ thống loại token không hợp lệ, áp nhiệt độ, giữ tối
đa `--top-k` ứng viên (0 giữ tất cả), chọn tập nhỏ nhất đạt `--top-p`
trên phân phối còn lại rồi chuẩn hóa và lấy mẫu theo seed. BOS và PAD bị
loại. Nếu còn một ký tự UTF-8 dang dở, token kế tiếp phải có thể hoàn tất
ký tự trong ngân sách còn lại. Quá trình dừng ở EOS, giới hạn ngữ cảnh hoặc
`--max-new-tokens`. Phần đầu quá dài sẽ báo lỗi.

## Kiểm định

```sh
cargo test --locked -p tf-nn --lib
cargo test --locked -p tf-nn --test language
cargo test --locked -p tf-nn --test sequence_gradients tied_causal_decoder -- --nocapture
cargo test --locked -p tf-rs --test text_cli
```

Kiểm thử đối chiếu 156 đạo hàm của decoder nhỏ bằng sai phân trung tâm,
so sánh cache với chạy cả chuỗi, kiểm tra xác suất lấy mẫu, đệm phải,
tích lũy gradient và tiếp tục từ checkpoint qua các tiến trình khác nhau.

Khi đọc kết quả, `initial_loss` và `train_loss` dùng cùng dữ liệu đầu vào.
`eval_loss` dùng tệp kiểm tra. Perplexity bằng exp(eval_loss) theo token.
Chỉ so sánh trực tiếp khi cùng từ vựng, cách chia cửa sổ và tập đánh giá.
Ba câu trong `text-eval.txt` ghép lại từ quen thuộc, quá ít để suy rộng
sang chất lượng sinh văn bản tiếng Việt nói chung.
