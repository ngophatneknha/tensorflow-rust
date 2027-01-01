# Tài liệu Kỹ thuật — `tensorflow-rust`

Để chạy thử bằng Rust, bắt đầu với [phân loại Iris và dữ liệu CSV](07-tabular.md) hoặc [mô hình CNN](05-functional-training.md). Nếu cần kiểm chứng kết quả, xem [quy ước đầu vào và đối chiếu với TensorFlow](06-quality.md). Các phần thiết kế dài hạn mô tả đề xuất, có thể thay đổi khi triển khai.

---

## Mục lục tài liệu

| Tài liệu | Nội dung chính | Khi nào nên đọc |
|---|---|---|
| [ARCHITECTURE.md](../ARCHITECTURE.md) | Bản đồ toàn cảnh 12 phân hệ TensorFlow, phân tích gap và 5 quyết định kiến trúc cốt lõi | Đọc đầu tiên để nắm bức tranh tổng thể |
| [01-codebase-guide.md](01-codebase-guide.md) | Sơ đồ các crate, cấu trúc file, vòng đời bộ nhớ và luồng forward/backward | Đọc trước khi sửa code hoặc debug |
| [02-how-to-extend.md](02-how-to-extend.md) | **Cẩm nang thực hành từng bước**: thêm Op mới xuyên 5 tầng, viết Layer/Loss/Optimizer, viết GPU Backend mới, expose ra Python (PyO3) | Mở song song khi bắt tay vào code tính năng mới |
| [03-milestone-guides.md](03-milestone-guides.md) | **Thiết kế kỹ thuật chi tiết cho Milestone 3, 4 & 5**: Functional API, Transformer, `tf.data` prefetch, TensorBoard `.tfevents`, `wgpu` GPU, `@tf.function` + Fusion, Safetensors/ONNX, Quantization, Distributed | Dùng làm bản thiết kế (RFC) khi tự làm tiếp từng Milestone |
| [04-api-reference.md](04-api-reference.md) | Bảng tra cứu đầy đủ API Rust (`tf_rs`) và Python (`tensorflow_rs`) kèm ví dụ chạy được ngay | Dùng để tra nhanh hàm, tham số và hành vi |
| [05-functional-training.md](05-functional-training.md) | Functional API, CNN có kết nối tắt, prefetch và TensorBoard | Chạy thử Milestone 3 bằng Rust và Python |
| [06-quality.md](06-quality.md) | Giới hạn số học, các trường hợp đối chiếu với TensorFlow và cách kiểm tra bản đóng gói | Trước khi phát hành hoặc sửa phép toán |
| [07-tabular.md](07-tabular.md) | Dùng Rust để chia tập, chuẩn hóa, huấn luyện và đánh giá dữ liệu bảng | Chạy thử, làm việc với CSV hoặc dùng API trong ứng dụng riêng |
| [08-stage2.md](08-stage2.md) | Logistic Regression, SVM, PCA và Gradient Boosting | Lưu mô hình, dự đoán trên dữ liệu mới và kiểm tra kết quả từng thuật toán |
| [09-pipelines.md](09-pipelines.md) | Pipeline, tạo đặc trưng và tìm tham số | Xử lý ô trống, mã danh mục, chọn mô hình, phân cụm và đo hiệu năng |
| [10-sequences.md](10-sequences.md) | Transformer, attention, LSTM, GRU và huấn luyện | Chạy ví dụ độc lập, truyền trạng thái, che vị trí và kiểm tra gradient |
| [11-language.md](11-language.md) | BPE, Embedding và Transformer chỉ có decoder | Huấn luyện từ văn bản, lưu trạng thái, sinh câu và kiểm định trên CPU |
| [12-acceleration.md](12-acceleration.md) | SIMD, MatMul, Flash Attention và WGPU | Chọn thiết bị, đo hiệu năng và đối chiếu số học |
| [13-gpu-training.md](13-gpu-training.md) | Tensor trên GPU, gradient và bộ tối ưu | Huấn luyện mạng nhỏ, kiểm tra số lần truyền dữ liệu và gộp kernel |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Quy trình cài đặt môi trường, lệnh build/test Rust & Python (`maturin`), chuẩn kiểm chứng đạo hàm và checklist trước khi push | Dùng hàng ngày khi phát triển & test |

---

## Trạng thái các Milestone

- [x] **Phase 1 — Core Foundation**: `Tensor`, broadcasting, `Backend` trait + `CpuBackend`, `GradientTape`, `Variable`, Keras `Sequential`, `tf-graph` IR, PyO3 bindings.
- [x] **Milestone 2 — Tensor & Autodiff Core**: `BFCAllocator` + Copy-on-Write, Multi-DType (8 kiểu `f16`/`bf16`..`bool`), Fancy Slicing & `boolean_mask`, `einsum` có vi phân, Higher-Order `GradientTape`, `custom_gradient`, `jacobian`, Forward-Mode `DualTensor` JVP, Python PEP-3118 Buffer Protocol + giải phóng GIL.
- [ ] **Milestone 3 — Modern Deep Learning & Data Pipeline** đang triển khai. Đã có [Functional API, prefetch và TensorBoard](05-functional-training.md). Xem [03-milestone-guides.md#milestone-3](03-milestone-guides.md#1-milestone-3--modern-deep-learning--data-pipeline).
- [ ] **Milestone 4 — GPU Acceleration & Graph Compiler**: Xem [03-milestone-guides.md#milestone-4](03-milestone-guides.md#2-milestone-4--gpu-acceleration--graph-compiler-mini-xla).
- [ ] **Milestone 5 — Ecosystem, Quantization & Distributed**: Xem [03-milestone-guides.md#milestone-5](03-milestone-guides.md#3-milestone-5--ecosystem-quantization--distributed).
