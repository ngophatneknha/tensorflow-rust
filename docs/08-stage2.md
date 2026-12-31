# Lưu mô hình và dự đoán bằng Rust

Chương trình `tf-tabular` chạy trên CPU. Các bước đọc CSV, huấn luyện, biến đổi dữ liệu, ghi tệp và dự đoán đều dùng Rust. Có thể dùng bản dựng sẵn như trong [hướng dẫn dữ liệu bảng](07-tabular.md) hoặc chạy `cargo build --release --locked -p tf-rs --bin tf-tabular` rồi mở terminal trong `target/release`.

## Từ bốn số đo đến tên loài hoa

Trong gói dựng sẵn, tệp `features.csv` có một dòng `5.1,3.5,1.4,0.2`. Nếu tự biên dịch, hãy tạo tệp cùng nội dung. Bốn cột theo thứ tự là chiều dài và chiều rộng đài hoa, chiều dài và chiều rộng cánh hoa, tính bằng cm.

```powershell
.\tf-tabular.exe --model logistic --pca 2 --save iris.json
.\tf-tabular.exe --load iris.json --csv features.csv
```

Trên Linux hoặc macOS, thay `.\tf-tabular.exe` bằng `./tf-tabular`. Lệnh đầu chia Iris thành 120 hàng để học và 30 hàng để đánh giá với seed 42. Chỉ 120 hàng học được dùng để tính trung bình, độ lệch chuẩn, trục PCA và trọng số. Tệp lưu chính mô hình đã đánh giá. Lệnh sau đọc tệp, áp dụng lại các phép biến đổi và in `Iris-setosa`. Mỗi hàng đầu vào cho một dòng kết quả. Đổi tên tệp đầu ra nếu `iris.json` đã tồn tại.

## Dữ liệu của bạn

Dùng `data.csv` trong [ví dụ hồi quy](07-tabular.md). Lưu hai dòng sau vào `new.csv`.

```csv
hours,exercises
5,2
```

```sh
./tf-tabular --model boost-reg --csv data.csv --header --save score.json
./tf-tabular --load score.json --csv new.csv --header
```

- Khi huấn luyện có giám sát, cột cuối là đích. Khi dự đoán, bỏ cột này. Nếu dùng `--header` lúc học, cần dùng lại khi dự đoán và giữ nguyên tên, thứ tự cột. Không có tiêu đề thì phần mềm chỉ kiểm tra được số cột và giá trị.
- Dùng số hữu hạn và dấu chấm thập phân. Tệp CSV đơn giản, không hỗ trợ trường có dấu phẩy trong ngoặc kép. Nhãn phân loại có thể là văn bản.
- Với `--model pca --pca 2`, mọi cột đều là đặc trưng. PCA độc lập trừ trung bình trên toàn bộ tệp rồi in tọa độ CSV. Có thể lưu trục bằng `--save`. Khi đánh giá mô hình có giám sát, dùng trực tiếp `--model svm --pca 2` để phần chuẩn hóa và PCA chỉ học từ tập huấn luyện.

## Chọn thuật toán

| Lựa chọn | Quy ước của phiên bản này | Cách đọc kết quả |
|---|---|---|
| `logistic` | Chuẩn hóa, tối ưu L-BFGS, tổng log loss cộng `l2 × ‖w‖² / 2`. Mặc định `l2 = 1`, không phạt hệ số chặn. Nhị phân có một logit cố định bằng 0, đa lớp dùng softmax. | `predict_proba` trả các cột theo `classes()`. |
| `svm`, `svm-rbf` | Chuẩn hóa, C-SVC với C = 1. Bộ giải SMO học từng cặp lớp. RBF dùng `exp(-gamma × ‖x − z‖²)`, CLI chọn gamma bằng nghịch đảo số chiều sau biến đổi. | Với các lớp a < b < c, `decision_function` trả điểm cho (a,b), (a,c), (b,c). Điểm dương nghiêng về lớp thứ hai trong cặp. Đây là điểm quyết định, không phải xác suất. |
| `pca` | SVD trên dữ liệu đã trừ trung bình. Phương sai mẫu chia cho n − 1. Tỷ lệ phương sai dùng tổng trên mọi trục. Cần ít nhất 2 hàng, có biến thiên và 1 ≤ K ≤ min(n, số cột). | `inverse_transform` tái tạo hình chiếu. Nếu bỏ trục có phương sai khác 0, kết quả chỉ xấp xỉ đầu vào. |
| `boost` | Bắt đầu bằng log tần suất lớp. Mỗi vòng khớp một cây hồi quy mỗi lớp với phần dư `one_hot(y) − softmax(scores)` tính cùng lúc trước vòng đó. | `predict_proba` trả phân phối theo thứ tự lớp. |
| `boost-reg` | Bắt đầu bằng trung bình đích, mỗi vòng khớp cây với phần dư y − dự đoán. | Xem MAE, RMSE theo đơn vị đích và R² trên tập giữ lại. |

Cả hai mô hình boosting mặc định dùng 100 vòng, tốc độ học 0,1, độ sâu tối đa 3 và tối thiểu 1 mẫu mỗi lá. API Rust cho phép chỉnh `BoostOptions`, `LogisticOptions` và `SvmOptions`. Với dữ liệu lớn, SVM theo cặp có thể tốn thời gian và bộ nhớ. Nên kiểm tra trên một phần dữ liệu trước.

## Lưu bằng API Rust

Thêm phụ thuộc `tf-rs` như trong [hướng dẫn Cargo](07-tabular.md). Ví dụ này lưu cả bộ chuẩn hóa và bộ phân loại.

```rust
use tf_rs::ml::{datasets::load_iris, preprocessing::Standardized, LogisticRegression, ModelFile};

fn main() -> tf_rs::Result<()> {
    let (train, test) = load_iris()?.stratified_split(0.2, 42)?;
    let model = Standardized::fit(train.features(), train.targets(), |x, y| {
        LogisticRegression::fit(x, y, Default::default())
    })?;
    model.save("classifier.json")?;
    let restored = Standardized::<LogisticRegression>::load("classifier.json")?;
    assert_eq!(model.predict(test.features())?, restored.predict(test.features())?);
    Ok(())
}
```

`ModelFile` dùng JSON phiên bản 1, giới hạn 128 MiB. API Rust có thể thay thế tệp cũ. Phải nạp đúng kiểu đã lưu. Gói CLI có kiểu riêng `tf-tabular`, chứa thêm tên cột nếu có, các phép biến đổi và tên lớp khi phân loại. Nạp gói này bằng `--load`. Các tệp phục vụ suy luận, không lưu trạng thái bộ tối ưu để tiếp tục huấn luyện.

Chỉ mở tệp từ nguồn tin cậy. Kiểm tra kiểu, phiên bản và kích thước không xác thực nguồn gốc. k-NN giữ các hàng học và SVM giữ các vectơ hỗ trợ. Xem lại dữ liệu nhạy cảm trước khi chia sẻ tệp JSON.

## Tái hiện kiểm thử

Từ thư mục gốc mã nguồn, chạy các lệnh sau. Sau khi Cargo đã tải đủ phụ thuộc, có thể thêm `--offline`.

```sh
cargo test --locked -p tf-ml --test stage2 -- --nocapture
cargo test --locked -p tf-ml --test persistence
cargo test --locked -p tf-rs --test tabular_cli
cargo test --locked --workspace
```

- Logistic Regression được so gradient bằng sai phân hữu hạn và kiểm tra nghiệm của phương trình `w = 2 / (1 + exp(w))` trên hai điểm đối xứng. Dữ liệu toàn số 0 kiểm tra xác suất theo tần suất ba lớp.
- SVM được kiểm tra với biên đã biết, ràng buộc C, dữ liệu trùng, XOR và giới hạn số lần cập nhật.
- PCA được kiểm tra với phổ phương sai đã biết, dữ liệu thiếu hạng, tái tạo và hiệp phương sai ngoài đường chéo của các tọa độ Iris. Trên toàn bộ Iris chưa chuẩn hóa, hai trục đầu giữ khoảng 92,46% và 5,31% phương sai.
- Boosting được so với công thức phần dư sau 1, 2 và 8 vòng, xác suất sau vòng đầu và mức giảm log loss. Trên hàm tổng hợp `y = x² + 0,2x` với `x = i/50 − 1`, i từ 0 đến 100, học trên 51 chỉ số chẵn và đánh giá trên 50 chỉ số lẻ cho R² khoảng 0,9946 và MAE khoảng 0,0202. Đây là bài kiểm tra nội suy.
- Kiểm thử tệp đối chiếu kết quả trước và sau khi nạp, từ chối kiểu hoặc phiên bản sai, tham số không hợp lệ và dữ liệu bị cắt. Kiểm thử CLI gọi tiến trình mới với từng lựa chọn mô hình.

### Số hàng Iris dự đoán đúng trên 30 hàng giữ lại

Kiểm thử `iris_multiclass_holdout_over_multiple_seeds` chia phân tầng 120/30. Mỗi lần đều học lại bộ chuẩn hóa trên 120 hàng rồi dùng chung cho bốn mô hình, không dùng PCA. RBF đặt gamma = 0,25. CLI mặc định dùng đặc trưng gốc cho boosting khi bỏ `--pca`.

| Seed | Logistic | SVM tuyến tính | SVM RBF | Boosting |
|---|---:|---:|---:|---:|
| 7 | 29 | 28 | 30 | 29 |
| 42 | 26 | 28 | 27 | 27 |
| 100 | 29 | 29 | 29 | 29 |
| 2026 | 29 | 29 | 28 | 29 |
| 8192 | 30 | 30 | 29 | 29 |
| Trung bình | 95,33% | 96,00% | 95,33% | 95,33% |

Các lần chia có thể dùng lại cùng một hàng kiểm tra. Đây là kiểm tra hồi quy trên bộ dữ liệu nhỏ. Không thể suy ra mô hình nào tốt nhất trên dữ liệu khác từ chênh lệch này.
