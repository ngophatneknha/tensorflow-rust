# 06 — Kiểm tra độ đúng và khả năng cài đặt

## Quy ước đầu vào

| Trường hợp | Hành vi cần kiểm tra |
|---|---|
| MSE và binary cross-entropy | Nhãn phải cùng shape với dự đoán. Có thể đổi giữa `[N]` và `[N, 1]` cho một đầu ra mỗi mẫu. Những shape khác trả lỗi để tránh so nhãn chéo giữa các mẫu. |
| Binary cross-entropy | Dùng `bce` cho xác suất, `bce_logits` cho logits. Với logits, công thức là `y · softplus(-z) + (1-y) · softplus(z)`. Phép tính giữ được gradient khi mô hình dự đoán sai với độ tự tin cao. |
| Categorical cross-entropy | Nhãn đặc phải cùng shape với dự đoán. Với nhãn thưa, dự đoán có shape `[N, C]` và nhãn `[N]` hoặc `[N, 1]`. Mỗi nhãn phải là số nguyên hữu hạn từ 0 đến C−1. |
| `Sequential.evaluate_accuracy` | Đầu ra `[N]` hoặc `[N, 1]` phải là xác suất. Dự đoán lớp 1 nếu xác suất lớn hơn 0,5. Với `[N, C]` và C > 1, dùng chỉ số lớn nhất, nhận nhãn thưa hoặc one-hot. |
| Nhiều đầu ra | `fit` cộng loss từng đầu ra rồi mới lan truyền ngược. Trọng số dùng chung chỉ cập nhật một lần. |
| Tensor rỗng | Phép nhân theo batch có đầu ra rỗng giữ đúng shape. Mean trên miền rỗng trả NaN với số thực. Vòng `fit` yêu cầu có mẫu. |
| GradientTape | Tape mặc định dùng một lần cho gradient hoặc Jacobian. Dùng `persistent=True` để gọi nhiều lần. Seed của VJP phải cùng shape với đích. |

Ví dụ nhãn `[0, 1]` và dự đoán `[[0.1], [0.9]]` có MSE xấp xỉ **0,01**. Nếu tự trừ hai tensor bằng toán tử thông thường, broadcast vẫn hợp lệ và tạo ra ma trận 2 × 2. Hàm loss căn chỉnh hai shape trước khi trừ.

## Dữ liệu và trọng số

Với Python, dùng `tf.constant([2**53 + 1], dtype="int64")` để giữ nguyên số nguyên lớn. Cả `item()` và `to_list()` trả về số nguyên Python. Phép cộng, trừ, nhân và chia giữa hai tensor nguyên kiểm tra tràn số. Phép chia nguyên bỏ phần thập phân về phía 0. Khi cần thương thực, hãy chuyển cả hai toán hạng sang kiểu thực trước khi chia. Không suy rộng quy tắc này sang phép nhân ma trận, reduction hay phép toán trộn số nguyên với số thực.

Tệp trọng số JSON phiên bản 1 lưu giá trị dưới dạng float32. Dựng lại mô hình theo cùng thứ tự và tên lớp khi nạp. Biến có tên tự sinh dạng `Variable:<số>` được ghép theo vị trí. Thư viện kiểm tra toàn bộ tệp trước khi thay đổi trọng số. Nếu giá trị chứa NaN hoặc vô cực, thao tác lưu trả lỗi và giữ lại bản trước. Thư mục đích cần cho phép tạo và đổi tên tệp tạm.

## Các phép kiểm tra độc lập

- [contracts.rs](../crates/tf-rs/tests/contracts.rs) kiểm tra lỗi đầu vào, batch rỗng, gradient ở logits cực trị, biến dùng chung và vòng đời tape.
- [numerics.rs](../crates/tf-rs/tests/numerics.rs) đối chiếu đạo hàm thuận với sai phân trung tâm, kiểm tra tính đối ngẫu giữa đạo hàm thuận và ngược, so sánh đồ thị với eager và kiểm tra các bước cập nhật optimizer. Phép thử số 16 bit duyệt mọi mẫu bit của float16 và bfloat16, kiểm tra vòng chuyển đổi với các giá trị không phải NaN và kiểm tra riêng NaN.
- [integration_tests.rs](../crates/tf-rs/tests/integration_tests.rs) chạy các đường huấn luyện, đạo hàm bậc cao, CNN, einsum, đồ thị và checkpoint.
- [test_contracts.py](../crates/tf-python/tests/test_contracts.py) và [test_tensorflow_rs.py](../crates/tf-python/tests/test_tensorflow_rs.py) kiểm tra API từ phía người dùng Python. Khi có TensorBoard, bộ test đọc lại giá trị scalar trong file sự kiện.

### Đối chiếu với TensorFlow

Dùng môi trường CPython 3.11 riêng đã cài wheel theo [hướng dẫn đóng góp](../CONTRIBUTING.md). Trên Linux x86-64, cài thêm gói tham chiếu rồi chạy:

```sh
python -m pip install tensorflow-cpu==2.20.0
python -I crates/tf-python/tests/compare_tensorflow.py
```

Nếu môi trường đã có TensorFlow 2.20.0 và NumPy, chỉ cần chạy lệnh thứ hai. Cả hai thư viện phải được cài trong cùng môi trường. Tùy chọn `-I` bỏ qua `PYTHONPATH` và thư mục user site.

Năm trường hợp đầu đối chiếu giá trị và gradient của nhân ma trận theo batch có broadcast, softmax trên trục giữa kèm mean, cắt rồi ghép lặp, điểm attention và nhánh residual. Mỗi đầu ra nhận trọng số khác nhau để phát hiện sai thứ tự phần tử. Dùng `rtol=2e-5` và `atol=2e-6` cho float32. Trường hợp thứ sáu so sánh loss và trọng số sau một bước SGD với logits từ −1000 đến 1000, sai số tuyệt đối của trọng số tối đa `1e-6`.

## Trước khi phát hành

Mỗi lần chạy GitHub Actions thành công giữ lại các wheel theo hệ điều hành và phiên bản Python trong 14 ngày. Trong mục **Actions**, chọn lần chạy ứng với commit đang xem rồi mở **Artifacts**. Đối chiếu tag Python và kiến trúc trong tên wheel với máy đang dùng. Khi thử bản do chính bạn dựng hoặc đã xem xét mã nguồn, giải nén một gói wheel vào thư mục trống rồi chạy `python scripts/check_wheel.py <thư-mục>` trong môi trường ảo riêng. Gói `python-sources` chứa mã nguồn để dựng lại phần mở rộng Python.

- Chạy lại [CI](../.github/workflows/ci.yml) trên commit dự kiến phát hành. Xem kết quả từng môi trường, đặc biệt khi đổi PyO3, Python hoặc phiên bản Rust.
- Dùng [check_wheel.py](../scripts/check_wheel.py) trong môi trường ảo riêng. Lệnh kiểm tra metadata, giấy phép, chữ ký kiểu, file cache và hai bộ kiểm thử sau cài đặt.
- Có thể tạo gói nguồn với `maturin sdist --manifest-path crates/tf-python/Cargo.toml --out target/sdist`. Thử tạo lại wheel từ gói nguồn trong thư mục mới và kiểm tra như trên.
- Phân biệt kiểm thử cài đặt, độ đúng số học và hiệu năng. Ví dụ CNN chỉ là bài thử tích hợp. Để công bố tốc độ, cần ghi rõ phiên bản, CPU, số luồng, kích thước tensor, thời gian khởi động và phân bố thời gian qua nhiều lần đo.

Hiện thư viện thực thi trên CPU. Nên huấn luyện bằng float32. Các phép nhân ma trận và reduction vẫn có đường tính nội bộ bằng float32 ngay cả khi tensor lưu dưới dạng float64. Đối chiếu sáu trường hợp trên chưa chứng minh tương thích đầy đủ với TensorFlow.
