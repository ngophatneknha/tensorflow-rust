# Mô hình chuỗi bằng Rust

## Chạy chương trình mẫu

Tải gói `tf-sequence` đúng hệ điều hành từ lần chạy CI của nhánh bạn muốn dùng. Giải nén ZIP và tệp `tf-sequence.tar.gz` bên trong. Nếu có mã nguồn, chạy `cargo build --locked --release -p tf-rs --bin tf-sequence` và mở terminal tại `target/release`.

```powershell
.\tf-sequence.exe --model transformer --save mean.json
.\tf-sequence.exe --model transformer --load mean.json --values 0.2,0.5,-0.1,0.4
```

Trên Linux và macOS, dùng `./tf-sequence`. Lệnh đầu học từ dữ liệu tổng hợp, khôi phục trọng số có lỗi xác thực thấp nhất và ghi tệp. Chọn tên mới nếu tệp đã tồn tại. Lệnh sau nạp lại bằng cùng `--model` và in kết quả dự đoán cùng đáp án 0,25. Khi dùng `--load`, chương trình bỏ qua huấn luyện. Không cần Python, kết nối mạng hay dữ liệu tải từ ngoài.

| Lựa chọn | Kiến trúc trong ví dụ |
|---|---|
| `lstm` | LSTM với 8 phần tử ẩn, dự đoán từ trạng thái cuối |
| `gru` | GRU reset-after với 8 phần tử ẩn |
| `attention` | Chiếu mỗi số thành vector 8 chiều, self-attention 2 đầu rồi lấy trung bình theo thời gian |
| `encoder` | Transformer encoder một khối, 2 đầu, width 8, FFN 12, lấy trung bình theo thời gian |
| `transformer` | Encoder và decoder, mỗi phía một khối. Decoder nhận một vector bắt đầu, dùng cross-attention để đọc nguồn |

Bài tập là **học trung bình cộng của bốn số trong đoạn [-1, 1]**. Lớp đầu ra tuyến tính khởi tạo bằng 0. Mỗi lần chạy dùng 48 mẫu huấn luyện, 16 mẫu xác thực và 32 mẫu kiểm tra. Các luồng sinh dữ liệu và khởi tạo trọng số dùng seed riêng suy ra từ `--seed`, mặc định 42. Mỗi epoch cập nhật một lần trên cả tập huấn luyện. Mặc định tối đa 80 epoch, dùng AdamW với tốc độ đỉnh 0,01, decay 0,001, warmup 8 bước rồi giảm theo cosine đến 0,001. Dừng sau 25 epoch không cải thiện.

- `initial_mse` và `train_mse` là lỗi bình phương trung bình trên tập học trước và sau huấn luyện.
- `validation_mse` là lỗi trên tập xác thực tại `best_epoch`. Chỉ số epoch bắt đầu từ 1.
- `test_mse` đo trên tập kiểm tra sau khi khôi phục trọng số. So với `zero_test_mse`, tức lỗi của cách luôn trả về 0 trên cùng các hàng.
- `prediction` là đầu ra mạng. `expected` được tính riêng từ bốn số để kiểm tra sau khi dự đoán.

Ví dụ dùng số thực và một đầu ra. Muốn làm mô hình ngôn ngữ, cần thêm bộ tách token, embedding, phép chiếu sang từ vựng, hàm mất mát theo token và dữ liệu huấn luyện phù hợp. Chương trình không chứa trọng số ngôn ngữ đã huấn luyện.

## API cho ứng dụng Rust

Trong ứng dụng nằm cạnh thư mục mã nguồn, thêm vào phần `[dependencies]` của Cargo.toml.

```toml
tf-rs = { path = "../tensorflow-rust/crates/tf-rs" }
```

### LSTM và GRU

```rust
use tf_rs::{keras::*, Result, Tensor, TrackedTensor};

fn main() -> Result<()> {
    let x = TrackedTensor::constant(Tensor::ones([2, 4, 3]));
    let lstm = Lstm::new(3, 8)?;
    let first = lstm.run(&x, None, Some(&[4, 2]))?;
    let next = lstm.run(&x, Some((&first.hidden, &first.cell)), None)?;
    assert_eq!(next.sequence.dims(), [2, 4, 8]);

    let gru = Gru::new(3, 8)?;
    let state = gru.run(&x, None, Some(&[4, 2]))?;
    let next = gru.run(&x, Some(&state.hidden), None)?;
    assert_eq!(next.hidden.dims(), [2, 8]);
    Ok(())
}
```

Đầu vào là f32 theo thứ tự lô, thời gian, số đặc trưng. `None` ở trạng thái đầu tạo trạng thái 0. `Some(&[4, 2])` cho biết hàng thứ hai chỉ có hai vị trí hợp lệ. Phần đệm bên phải cho đầu ra 0 và giữ nguyên trạng thái gần nhất. Độ dài 0 giữ nguyên trạng thái đầu. Khi nối nhiều đoạn, giữ nguyên vị trí các mẫu trong lô. Dùng `stop_gradient()` trên trạng thái truyền tiếp để ngắt đạo hàm giữa các đoạn nếu cần.

- LSTM ghép cổng theo thứ tự input, forget, candidate, output. Bias của forget khởi tạo bằng 1, các bias còn lại bằng 0. Trạng thái gồm hidden và cell.
- GRU ghép theo thứ tự update, reset, candidate. Cổng reset nhân phần hồi quy của candidate sau phép nhân ma trận và cộng bias hồi quy. Update là tỷ trọng giữ trạng thái cũ.
- Trong `Sequential` hoặc `FunctionalModel`, mặc định lớp trả trạng thái ẩn cuối cùng. Dùng `.return_sequences(true)` để trả mọi bước. Phương thức `run` luôn trả cả chuỗi và trạng thái.

### Multi-Head Attention

```rust
use tf_rs::{keras::*, Result, Tensor, TrackedTensor};

fn main() -> Result<()> {
    let x = TrackedTensor::constant(Tensor::ones([1, 3, 8]));
    let layer = MultiHeadAttention::new(8, 2)?.causal(true);
    let mask = Tensor::from_vec_bool(vec![
        true, true, false,
        true, true, false,
        false, false, false,
    ], [1, 3, 3])?;
    let (output, weights) = layer.attend(&x, &x, &x, Some(&mask), false)?;
    assert_eq!(output.dims(), [1, 3, 8]);
    assert_eq!(weights.dims(), [1, 2, 3, 3]);
    Ok(())
}
```

Với B mẫu, H đầu, Q truy vấn, K khóa và chiều D chia hết cho H, truyền query có dạng `[B,Q,D]`, key và value dạng `[B,K,D]`. Có thể dùng hai độ dài khác nhau cho cross-attention. Mỗi đầu tính softmax theo trục khóa sau khi chia tích vô hướng cho căn bậc hai của D/H. Kết quả trả về bao gồm trọng số trước dropout dạng `[B,H,Q,K]`.

Mặt nạ bool `[B,Q,K]` dùng chung giữa các đầu. `true` nghĩa là được phép nhìn thấy. Chế độ causal yêu cầu Q = K và chặn mọi khóa sau vị trí truy vấn. Hàng bị che hoàn toàn trả cả trọng số và vector đầu ra bằng 0, kể cả khi lớp chiếu có bias. Bộ nhớ attention tăng theo B × H × Q × K.

### Transformer encoder và decoder

```rust
use tf_rs::{keras::*, Result, Tensor, TrackedTensor};

fn main() -> Result<()> {
    let cfg = TransformerConfig {
        width: 8, heads: 2, ff_width: 16, depth: 2, dropout: 0.1,
    };
    let model = Transformer::new(cfg)?;
    let source = TrackedTensor::constant(Tensor::ones([2, 5, 8]));
    let shifted = TrackedTensor::constant(Tensor::zeros([2, 3, 8]));
    let memory = model.encode(&source, Some(&[5, 4]), false)?;
    let out = model.decode(&memory, &shifted, Some(&[5, 4]), Some(&[3, 2]), false)?;
    assert_eq!(out.dims(), [2, 3, 8]);
    Ok(())
}
```

Mỗi phía cộng mã vị trí sin/cos một lần, chuẩn hóa trước từng nhánh attention và FFN, cộng kết nối tắt và chuẩn hóa lần cuối. FFN dùng GELU. Decoder dùng self-attention nhân quả, sau đó cross-attention với đầu ra encoder. `depth` là số khối độc lập ở mỗi phía. Chiều ẩn tối thiểu là 2.

Trong bài toán dự đoán token kế tiếp, chuẩn bị đầu vào decoder bằng token bắt đầu nối với chuỗi đích bỏ token cuối. Mặt nạ nhân quả cho phép thấy vị trí hiện tại, vì vậy đưa nguyên chuỗi đích vào sẽ làm lộ đáp án. Khi có đệm, truyền độ dài nguồn nhất quán cho cả hai lời gọi và loại các vị trí đệm khỏi hàm mất mát. `transform` kết hợp hai bước. Có thể dùng lại bộ nhớ nguồn khi sinh từng bước. Decoder hiện tính lại tiền tố, chưa có bộ nhớ đệm key/value.

`TransformerEncoder` dùng trực tiếp trong `Sequential`, tùy chọn `.causal(true)`. `Transformer` triển khai `Model` cho hai đầu vào không có đệm và một đầu ra ẩn. Dùng `transform` với độ dài cụ thể trong vòng huấn luyện tùy chỉnh. Mô hình nhận embedding f32. Hãy kiểm tra dữ liệu hữu hạn và đặt phần đệm bằng 0 trước khi đưa vào.

## Huấn luyện và lưu trạng thái

- `AdamW::new(lr, decay)` tách weight decay khỏi gradient. `Scheduled::cosine` nhận số bước warmup, tổng số lần cập nhật và tốc độ sàn. Lịch tính theo lần cập nhật, không theo epoch.
- `EarlyStopping::fit` nhận riêng tập huấn luyện và tập xác thực, khôi phục trạng thái mô hình của lần cải thiện tốt nhất theo `min_delta`. Trạng thái optimizer vẫn ở lần cập nhật cuối. Để đánh giá cuối, dùng tập kiểm tra chưa tham gia chọn epoch.
- `BatchNorm` chuẩn hóa theo kênh cuối và dùng phương sai tổng thể của lô. Khi suy luận, dùng trung bình và phương sai trượt. Hai đại lượng này nằm trong checkpoint và không được optimizer cập nhật.
- `ResidualConv2D` giữ số kênh và kích thước ảnh qua hai tích chập 3 × 3 kèm BatchNorm và nhánh tắt. `GlobalAveragePool2D` lấy trung bình hai chiều không gian trên dữ liệu NHWC.
- Checkpoint JSON lưu tham số và thống kê suy luận. Khi nạp, dựng lại cùng kiến trúc, thứ tự lớp và tùy chọn. Tệp không lưu cấu trúc mạng, trạng thái ẩn tạm thời hoặc bộ tối ưu. Chỉ nạp tệp từ nguồn tin cậy.

## Kiểm định có thể chạy lại

```sh
cargo test --locked --workspace
cargo test --locked --release -p tf-nn -- --nocapture
cargo test --locked -p tf-rs --test sequence_cli
```

Kiểm thử trong `crates/tf-nn/tests` đối chiếu LSTM và GRU với phương trình vô hướng f64 qua ba bước, kiểm tra cách chia đoạn và trạng thái đầu. Với attention, kiểm tra từng đầu bằng ma trận chiếu đơn vị, hàng bị che và logits lớn. Với Transformer, thay đổi phần đệm và token tương lai rồi kiểm tra cả đầu ra và đạo hàm. Một bài tập riêng giữ nguyên đầu vào decoder, chỉ thay đổi dấu ở nguồn để kiểm tra đường truyền qua cross-attention.

`sequence_gradients.rs` dùng sai phân trung tâm với bước 0,002 trên từng phần tử đầu vào, trạng thái và tham số của các mạng nhỏ cố định. Mỗi đạo hàm phải có sai lệch tuyệt đối dưới `0.0005 + 0.003 × |đạo hàm số|`. Kiểm tra này gồm 60 đạo hàm LSTM, 52 GRU, 144 attention, 414 Transformer và 20 BatchNorm.

### Kết quả bài tập trung bình cộng

Đo trên bản Release Windows x64 với một luồng Rayon. Chạy mặc định tối đa 80 epoch, giữ nguyên cấu hình và đổi seed lần lượt thành 101, 211, 307, 401, 503. Với mỗi seed, mọi kiến trúc dùng cùng tập số đầu vào.

| Mô hình | MSE kiểm tra trung bình | Nhỏ nhất | Lớn nhất |
|---|---:|---:|---:|
| Luôn dự đoán 0 | 0,083336 | — | — |
| LSTM | 0,000870 | 0,000467 | 0,001194 |
| GRU | 0,000889 | 0,000281 | 0,002410 |
| Multi-Head Attention | 0,000070 | 0,000009 | 0,000129 |
| Transformer encoder | 0,001139 | 0,000534 | 0,001884 |
| Transformer encoder-decoder | 0,001282 | 0,000392 | 0,003234 |

Cách lấy trung bình phù hợp trực tiếp với bài tập này. Điểm số không đủ để xếp hạng các kiến trúc cho văn bản, dự báo chuỗi thời gian hoặc dữ liệu thực tế. Kiểm thử nhớ ký hiệu đầu trong tám chuỗi nhị phân kiểm tra riêng khả năng học phụ thuộc thứ tự của LSTM và GRU trên chính các chuỗi đó.
