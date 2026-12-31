# Pipeline, chọn mô hình và tạo đặc trưng bằng Rust

## Thử trong hai lệnh

Dùng thư mục đã giải nén của `tf-tabular`, có sẵn `features.csv`. Nếu tự biên dịch bằng `cargo build --release --locked -p tf-rs --bin tf-tabular`, mở terminal tại `target/release` và tạo `features.csv` chứa một dòng `5.1,3.5,1.4,0.2`.

```powershell
.\tf-tabular.exe --model logistic --degree 2 --grid 0.1,1,10 --folds 5 --save pipeline.json
.\tf-tabular.exe --load pipeline.json --csv features.csv
```

Trên Linux và macOS, dùng `./tf-tabular`. Chọn đường dẫn mới cho `--save` nếu tệp đã tồn tại. Lệnh sau in `Iris-setosa` mà không cần huấn luyện lại.

### Hiểu kết quả khi chọn tham số

1. Từ 150 hàng Iris, chương trình tách riêng 30 hàng kiểm tra bằng seed 42. Chỉ 120 hàng còn lại được dùng để chọn L2.
2. Ba giá trị L2 dùng chung 5 lượt chia phân tầng. Mỗi lượt học trên 96 hàng rồi tính điểm trên 24 hàng. Đa thức bậc 2 tạo 14 cột từ 4 số đo. Mỗi lượt tự học trung bình và độ lệch chuẩn.
3. Mỗi dòng `cv_candidate` chứa điểm từng lượt, trung bình và độ lệch chuẩn tổng thể. Khi hòa điểm, chọn cấu hình được đánh giá trước.
4. Chương trình huấn luyện lại cấu hình thắng trên 120 hàng, đánh giá một lần trên 30 hàng đã tách riêng rồi lưu mô hình của 120 hàng.

| L2 | Accuracy trung bình trên 5 lượt | Độ lệch chuẩn |
|---:|---:|---:|
| 0,1 | 98,33% | 2,04 điểm phần trăm |
| 1 | 99,17% | 1,67 điểm phần trăm |
| 10 | 96,67% | 4,86 điểm phần trăm |

Kết quả đo với các lệnh trên chọn L2 = 1. **Độ chính xác trên tập kiểm tra riêng là 28/30, tức 93,33%.** Điểm 99,17% dùng để chọn cấu hình. Một lần chia Iris chưa đủ để kết luận về hiệu năng trên dữ liệu khác. Tránh chọn lại tham số nhiều lần sau khi xem điểm tập kiểm tra.

## Dùng CSV có ô trống và cột danh mục

Lưu dữ liệu dưới đây vào `train.csv`. Cột đầu là mã nhóm dạng số và cột cuối là nhãn. Có một ô trống ở cột thứ hai.

```csv
id,value,group
1,0,a
2,1,b
1,2,a
2,3,b
1,,a
2,5,b
1,6,a
2,7,b
1,8,a
2,9,b
1,10,a
2,11,b
```

Lưu các hàng mới vào `query.csv`, bỏ cột nhãn.

```csv
id,value
1,
2,5
3,1
```

```sh
./tf-tabular --csv train.csv --header --model logistic --impute median --one-hot 1 --degree 2 --grid 0.1,1,10 --trials 2 --folds 3 --seed 42 --save groups.json
./tf-tabular --load groups.json --csv query.csv --header
```

Đây là ví dụ kiểm tra quy trình với dữ liệu tổng hợp. Lệnh đầu lấy ngẫu nhiên hai vị trí khác nhau trong danh sách ba ứng viên. Khi giữ nguyên seed và thứ tự đầu vào, lựa chọn lặp lại được. Mã 3 chưa xuất hiện trong lúc học nên khối one-hot của nó toàn số 0 trước khi chuẩn hóa. Kiểm tra kỹ ý nghĩa của danh mục chưa biết ở ứng dụng thực tế.

### Quy tắc xử lý đặc trưng

CLI áp dụng các bước được chọn theo thứ tự sau, bất kể vị trí tham số trên dòng lệnh.

| Bước | CLI | API trong `tf_rs::ml` |
|---|---|---|
| Điền khuyết | `--impute mean`, `median` hoặc `mode` | `preprocessing::SimpleImputer` còn hỗ trợ `ImputeStrategy::Constant(v)`. Nếu đồng hạng, mode lấy số nhỏ nhất. Cột thiếu toàn bộ cần một hằng số. |
| Mã hóa | `--one-hot 1,3` chọn cột 1 và 3, đếm từ 1 | `OneHotEncoder` dùng chỉ số từ 0 và mã số hữu hạn. Các mức xếp tăng dần, thay tại vị trí cột gốc. `UnknownCategory::Error` hoặc `Ignore` điều khiển mức mới. |
| Đa thức | `--degree 2` tạo x, y, x², xy, y² cho hai cột | `PolynomialFeatures` nhận bậc 1 đến 32 và tùy chọn thêm cột hằng. Tối đa 1 triệu đơn thức khác hằng. |
| Chuẩn hóa | Tự động với logistic, SVM, k-NN, MLP hoặc khi ghép PCA vào học có giám sát | `Step::Standardize` hoặc `Step::MinMax` |
| Giảm chiều | `--pca K` | `Step::Pca(K)` |

Đầu vào CSV là số, ngoại trừ nhãn phân loại. Với cột danh mục dạng chữ, cần quy ước mã số ổn định trước khi nhập. Không dùng số thứ tự hàng làm đặc trưng. Nếu cột danh mục có ô trống, mode giữ được một mã hợp lệ trong tập huấn luyện. Mean và median có thể sinh ra mã mới. Chính sách điền khuyết CLI áp dụng cho mọi cột.

Mặc định từ chối ô trống. Khi bật điền khuyết, chỉ trường rỗng được coi là thiếu. Chuỗi `NaN`, vô cực và số sai định dạng vẫn gây lỗi. Trong Rust, dùng `Dataset::with_missing` với `f64::NAN` hoặc `datasets::from_csv_with_missing`, rồi đặt `Step::Impute` đầu tiên. Khi nạp lại bằng CLI, chỉ truyền `--load`, `--csv` và `--header` nếu tệp huấn luyện có tiêu đề. Tên và thứ tự cột phải khớp.

## Tìm tham số

| Mô hình CLI | Ý nghĩa của từng phần tử `--grid` | Tiêu chí |
|---|---|---|
| `logistic` | L2 dương | Accuracy cao nhất |
| `svm`, `svm-rbf` | C dương | Accuracy cao nhất |
| `knn` | Số láng giềng nguyên dương, không vượt kích thước tập học nhỏ nhất | Accuracy cao nhất |
| `ridge` | Alpha không âm | MSE thấp nhất |

Mặc định thử toàn bộ danh sách với 5 lượt. `--trials N` lấy mẫu không hoàn lại theo vị trí. Tránh giá trị trùng trong danh sách. Phân loại yêu cầu mỗi lớp trong tập huấn luyện ngoài có ít nhất K hàng cho K lượt. Hồi quy dùng K-fold xáo trộn. Khi một lần khớp thất bại, thông báo ghi rõ ứng viên và lượt gây lỗi. Không dùng cách chia ngẫu nhiên này cho chuỗi thời gian hay các hàng phụ thuộc theo nhóm.

### Tìm nhiều tham số qua API Rust

Từ thư mục gốc chạy `cargo run --locked -p tf-ml --example pipeline_search`. Ví dụ trong `crates/tf-ml/examples/pipeline_search.rs` thử tích Descartes của hai bậc đa thức và ba giá trị L2. Để thử một phần danh sách, thay `GridSearchCV::new(grid, Objective::Maximize)` bằng `RandomizedSearchCV::new(grid, 3, 42, Objective::Maximize)`.

Đoạn sau dùng API cấp cao trong một ứng dụng có phụ thuộc `tf-rs` như [hướng dẫn Cargo](07-tabular.md).

```rust
use tf_rs::ml::{datasets::load_iris, metrics::accuracy_score, model_selection::*, *};

fn main() -> tf_rs::Result<()> {
    let (train, test) = load_iris()?.stratified_split(0.2, 42)?;
    let folds = stratified_k_fold(train.targets(), 5, Some(42))?;
    let search = GridSearchCV::new(vec![1, 3, 5, 7], Objective::Maximize);
    let result = search.fit(&train, &folds, |fold, &k| {
        Pipeline::fit(fold.features(), fold.targets(), &[Step::Standardize], |x, y| {
            KNeighborsClassifier::fit(x, y, k)
        })
    }, accuracy_score)?;
    println!("k = {}", result.best().params);
    result.model.save("knn-pipeline.json")?;
    let loaded = Pipeline::<KNeighborsClassifier>::load("knn-pipeline.json")?;
    let predicted = loaded.predict(test.features())?;
    println!("accuracy = {}", accuracy_score(test.targets(), &predicted)?);
    Ok(())
}
```

`FeaturePipeline::fit_transform` trả cả chuỗi đã học và ma trận huấn luyện. Dùng `Pipeline<M>` để lưu các bước cùng mô hình. Với hàm điểm dựa trên xác suất, dùng `GridSearchCV::fit_with` rồi gọi `pipeline.model().predict_proba(&pipeline.features().transform(rows)?)` bên trong hàm đánh giá. Với tìm ngẫu nhiên, gọi `sample()?` để lấy danh sách đã chọn trước khi dùng `fit_with`.

Tệp Rust và gói CLI dùng kiểu riêng như [quy ước lưu mô hình](08-stage2.md). Không chia sẻ tệp nếu chứa hàng huấn luyện, vectơ hỗ trợ hoặc mã danh mục nhạy cảm.

## Thuật toán bổ sung

| API | Hành vi và cách kiểm tra |
|---|---|
| `AdaBoostClassifier` / `ada` | SAMME đa lớp với cây một lần chia tối thiểu hóa lỗi có trọng số. CLI dùng 100 vòng, tốc độ 0,7. Kiểm tra trọng số vòng đầu và trường hợp không tốt hơn đoán ngẫu nhiên. |
| `ExtraTreesClassifier` / `extra` | Dùng toàn bộ hàng cho mỗi cây, lấy ngưỡng ngẫu nhiên trên từng đặc trưng được xét. Kiểm tra phân phối ở lá và tính lặp lại giữa 1 và 4 luồng. |
| `GradientBoostingClassifier::fit_histogram` / `hist` và `GradientBoostingRegressor::fit_histogram` / `hist-reg` | Chia theo thứ hạng các giá trị phân biệt trong tập học, từ 2 đến 256 nhóm, mặc định CLI là 32. Kiểm tra kết quả trên bài toán 2 và 4 nhóm có đáp án biết trước. |
| `dbscan` | Bán kính Euclid, tính cả chính điểm đang xét. Nhiễu có nhãn `None`. Kiểm tra điểm biên ban đầu bị coi là nhiễu. |
| `agglomerative` | Liên kết đơn, đầy đủ hoặc trung bình theo số điểm. Lưu ma trận khoảng cách, thời gian O(n³), chỉ phù hợp tập nhỏ. |
| `GaussianMixture` | EM với hiệp phương sai đường chéo, khởi tạo k-means có seed, phương sai sàn 10⁻⁶. Kiểm tra xác suất hậu nghiệm, trung bình có trọng số và cụm trùng điểm. |
| `metrics` | ROC-AUC và PR-AUC nhị phân dùng nhãn 0/1, gộp các điểm đồng hạng. PR-AUC tích phân hình thang, bắt đầu ở recall 0 và precision 1. Log loss dùng log tự nhiên. Silhouette dùng khoảng cách Euclid, cụm một phần tử đóng góp 0. |

Ba phương pháp phân cụm mới và các thước đo bổ sung nằm trong API Rust. DBSCAN và phân cụm phân cấp trả nhãn cho tập đã cung cấp. Không có bước dự đoán điểm mới cho hai phương pháp này.

## Kiểm định và giới hạn

```sh
cargo test --locked --workspace
cargo test --locked --release -p tf-ml --test pipeline -- --nocapture
cargo test --locked --release -p tf-ml --test ensembles -- --nocapture
cargo test --locked -p tf-ml --test unsupervised
cargo test --locked -p tf-rs --test tabular_cli
cargo run --release --locked -p tf-ml --example bench_scaling
```

Kiểm thử Ridge dùng 23 hàng tổng hợp có ô thiếu. Trên 100 seed, mỗi seed dùng 5 lượt và alpha thuộc {0, 1, 20}. Từng lượt tính độc lập trung bình, độ lệch chuẩn, nghiệm Ridge một chiều và MSE. Ngưỡng sai số tuyệt đối cho cả 1.500 phép đối chiếu là 10⁻¹⁰. Các ca khác kiểm tra rò rỉ qua danh mục chỉ xuất hiện ở tập xác thực, tệp sai kích thước và ứng viên đồng điểm.

Bộ đo tốc độ so chuẩn hóa trên ma trận 8.192 × 129 với công thức vô hướng, kiểm tra trùng kết quả rồi in trung vị 11 lần chạy. Thời gian có thể thay đổi theo CPU, tải máy và cấu hình trình biên dịch. Không dùng thời gian tuyệt đối làm tiêu chí CI.

Dữ liệu phải vừa RAM. Mỗi lần mở rộng one-hot hoặc đa thức bị giới hạn ở 67.108.864 giá trị f64, chưa tính bộ nhớ tạm. Hai hàm tạo K-fold vật hóa tối đa 67.108.864 chỉ số. Giảm bậc, số lượt hoặc kích thước lô dự đoán khi cần.
