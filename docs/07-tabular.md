# Học máy trên dữ liệu bảng bằng Rust

## Chạy thử không cần cài công cụ lập trình

Trong mục **Actions** của dự án, mở lần chạy CI thành công của phiên bản bạn muốn dùng. Chọn tệp `tf-tabular` đúng hệ điều hành và kiến trúc CPU. Giải nén ZIP, sau đó giải nén `tf-tabular.tar.gz`. Mở terminal trong thư mục vừa giải nén.

Trên Windows PowerShell, chạy lần lượt hai lệnh sau.

```powershell
.\tf-tabular.exe
.\tf-tabular.exe --model mlp
```

Trên Linux hoặc macOS, dùng `./tf-tabular` và `./tf-tabular --model mlp`. Nếu trình giải nén làm mất quyền chạy trên Unix, khôi phục bằng `chmod +x tf-tabular`.

Lệnh đầu dùng Random Forest gồm 100 cây. Lệnh thứ hai dùng mạng nơ-ron có một lớp ẩn 16 nút, ReLU, Adam và 60 epoch. Cả hai chạy trên CPU và đọc dữ liệu Iris nhúng sẵn. Chương trình chỉ in kết quả trên máy, không gửi tệp đi đâu.

### Đọc kết quả

- `train=120 test=30` cho biết số mẫu dùng để học và số mẫu giữ lại để đánh giá. Mặc định mỗi loài có 10 mẫu trong tập kiểm tra.
- `accuracy` là tỷ lệ dự đoán đúng. `macro_f1` là trung bình F1 của các lớp với trọng số ngang nhau.
- Ma trận nhầm lẫn có hàng là lớp thật, cột là lớp dự đoán. Tên lớp ở cuối mỗi hàng cũng cho biết thứ tự cột. Các ô ngoài đường chéo là những trường hợp phân loại sai.
- Có thể thử `--seed 7` để đổi cách chia tập. Đừng chọn seed theo điểm kiểm tra. Với dự án thực tế, cần dành tập đánh giá cuối riêng sau khi chọn mô hình.

## Dùng tệp riêng

Để điền ô trống, mã hóa cột danh mục dạng số hoặc chọn tham số theo từng lượt chia, xem [hướng dẫn Pipeline](09-pipelines.md).

Mỗi dòng chứa các đặc trưng số hữu hạn, phân cách bằng dấu phẩy. Cột cuối là nhãn hoặc giá trị cần dự đoán. Tệp UTF-8 có thể có tiêu đề khi truyền `--header`. Bỏ qua dòng trống và dòng bắt đầu bằng `#`. Bộ đọc đơn giản này không xử lý trường có dấu phẩy trong ngoặc kép. Mặc định mọi đặc trưng phải có giá trị số hữu hạn.

Lưu ví dụ sau thành `data.csv`.

```csv
hours,exercises,score
1,0,12
2,2,18
3,1,18
4,4,26
5,3,26
6,1,24
7,5,34
8,3,32
9,4,36
10,6,42
```

```sh
./tf-tabular --csv data.csv --header --model linear --test-size 0.3 --seed 42
```

Ví dụ tổng hợp này tuân theo công thức `score = 10 + 2 * hours + 2 * exercises`. Sai số MAE và RMSE xấp xỉ 0, R² xấp xỉ 1. Đây là cách kiểm tra việc đọc dữ liệu và khớp hệ số.

| Tham số `--model` | Dữ liệu đích | Cách huấn luyện |
|---|---|---|
| `forest` | Nhãn | Lấy mẫu có hoàn lại cho mỗi cây, lấy trung bình xác suất |
| `tree` | Nhãn | Cây quyết định theo Gini |
| `knn` | Nhãn | Chuẩn hóa rồi tìm 5 láng giềng gần nhất |
| `bayes` | Nhãn | Gaussian Naive Bayes |
| `mlp` | Nhãn | Chuẩn hóa rồi huấn luyện mạng nơ-ron float32 |
| `logistic` | Nhãn | Chuẩn hóa và tối ưu log loss có phạt L2 |
| `svm`, `svm-rbf` | Nhãn | Chuẩn hóa và phân loại theo cặp bằng nhân tuyến tính hoặc RBF |
| `boost` | Nhãn | Mỗi vòng học một cây cho từng lớp |
| `boost-reg` | Số thực | Học cây trên phần dư của vòng trước |
| `pca` | Không có cột đích | Chiếu các hàng lên `--pca K` trục, mặc định 2 |
| `ada`, `extra`, `hist` | Nhãn | AdaBoost, Extra Trees hoặc Gradient Boosting theo histogram |
| `hist-reg` | Số thực | Hồi quy Gradient Boosting theo histogram |
| `linear` | Số thực | Hồi quy bình phương tối thiểu bằng phân rã QR |
| `ridge` | Số thực | Hồi quy Ridge với alpha bằng 1, không phạt hệ số chặn |

Phân loại yêu cầu từ 2 đến 4096 lớp. Mỗi lớp cần ít nhất hai mẫu và phải có mặt ở cả hai tập. Nếu không chia được, điều chỉnh `--test-size` hoặc bổ sung dữ liệu. Hồi quy cần ít nhất hai mẫu trong tập kiểm tra để tính R². Hãy thử Ridge nếu các cột phụ thuộc tuyến tính.

## Dùng Cargo và thư viện

Từ thư mục gốc mã nguồn, dùng Rust stable và trình liên kết phù hợp với máy.

```sh
cargo test --locked --workspace
cargo run --locked -p tf-rs --bin tf-tabular -- --model knn
cargo run --locked -p tf-rs --example residual_cnn
cargo doc --locked -p tf-ml --no-deps --open
```

Sau lần tải các crate phụ thuộc, có thể chạy lại với `--offline`. Toàn bộ các lệnh trên hoạt động mà không cần cài Python hoặc TensorFlow.

Trong ứng dụng Rust đặt cạnh thư mục `tensorflow-rust`, thêm dòng sau vào mục `[dependencies]` trong Cargo.toml.

```toml
tf-rs = { path = "../tensorflow-rust/crates/tf-rs" }
```

Ví dụ đánh giá chéo 5 phần bên dưới khớp lại bộ chuẩn hóa bên trong từng phần để không dùng thông tin từ tập kiểm tra.

```rust
use tf_rs::ml::{
    datasets::load_iris, metrics::accuracy_score, model_selection::cross_validate,
    preprocessing::Standardized, KNeighborsClassifier,
};

fn main() -> tf_rs::Result<()> {
    let data = load_iris()?;
    let scores = cross_validate(&data, 5, Some(42), |train, test| {
        let model = Standardized::fit(train.features(), train.targets(), |x, y| {
            KNeighborsClassifier::fit(x, y, 5)
        })?;
        accuracy_score(test.targets(), &model.predict(test.features())?)
    })?;
    println!("{scores:?}");
    Ok(())
}
```

API còn cung cấp `KMeans::fit(features, k, seed)`, `MinMaxScaler`, `Dataset::from_tensor` và `Dataset::to_tensor`. Dùng `classes()` để đọc thứ tự cột của `predict_proba()`. Các mô hình bảng dùng f64, còn `to_tensor()` chuyển sang f32 để huấn luyện mạng nơ-ron. Dữ liệu phải vừa bộ nhớ. Đánh giá chéo thông thường không dành cho chuỗi thời gian hoặc các hàng cùng một đối tượng cần nằm chung một nhóm.

CLI đánh giá một lần chia tập khi học có giám sát. Xem [hướng dẫn lưu mô hình và dự đoán](08-stage2.md) để dùng `--save`, `--load` và kết hợp PCA với các mô hình trên.

## Kiểm chứng và nguồn dữ liệu

Chạy `cargo test --locked -p tf-ml --test reference` để đối chiếu các giá trị cố định tính bằng scikit-learn 1.9.1. Tệp `crates/tf-ml/tests/reference.rs` chứa đầu vào, tham số, đầu ra và ngưỡng sai số tuyệt đối 1e-12. Với Random Forest, kiểm thử so sánh xác suất dự đoán giữa 1 và 4 luồng cùng seed. Kết quả này chỉ kiểm tra tính lặp lại trong cấu hình được thử.

Dữ liệu [Iris của R. A. Fisher (1936)](https://doi.org/10.24432/C56C76) lấy từ UCI, theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dùng bản `bezdekIris.data`, đổi tên thành `iris.csv` và chuẩn hóa ký tự xuống dòng cuối. Thông tin chi tiết nằm trong `NOTICE.md` đi kèm.
