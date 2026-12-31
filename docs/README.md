# Tài liệu Kỹ thuật — `tensorflow-rust`

Chào mừng bạn đến với bộ tài liệu phát triển của **`tensorflow-rust`** (`tf-rs` / `tensorflow_rs`). Bộ tài liệu này được biên soạn để giúp bạn nắm vững toàn bộ kiến trúc hiện có và tự tin triển khai tiếp các giai đoạn nâng cao (Milestone 3, 4, 5).

---

## Mục lục tài liệu

| Tài liệu | Nội dung chính | Khi nào nên đọc |
|---|---|---|
| [ARCHITECTURE.md](../ARCHITECTURE.md) | Bản đồ toàn cảnh 12 phân hệ TensorFlow, phân tích gap và 5 quyết định kiến trúc cốt lõi | Đọc đầu tiên để nắm bức tranh tổng thể |
| [01-codebase-guide.md](01-codebase-guide.md) | Giải thích chi tiết toàn bộ 6 crates, cấu trúc file, vòng đời bộ nhớ, luồng forward/backward và thiết kế nội bộ | Đọc trước khi sửa code hoặc debug |
| [02-how-to-extend.md](02-how-to-extend.md) | **Cẩm nang thực hành từng bước**: thêm Op mới xuyên 5 tầng, viết Layer/Loss/Optimizer, viết GPU Backend mới, expose ra Python (PyO3) | Mở song song khi bắt tay vào code tính năng mới |
| [03-milestone-guides.md](03-milestone-guides.md) | **Thiết kế kỹ thuật chi tiết cho Milestone 3, 4 & 5**: Functional API, Transformer, `tf.data` prefetch, TensorBoard `.tfevents`, `wgpu` GPU, `@tf.function` + Fusion, Safetensors/ONNX, Quantization, Distributed | Dùng làm bản thiết kế (RFC) khi tự làm tiếp từng Milestone |
| [04-api-reference.md](04-api-reference.md) | Bảng tra cứu đầy đủ API Rust (`tf_rs`) và Python (`tensorflow_rs`) kèm ví dụ chạy được ngay | Dùng để tra nhanh hàm, tham số và hành vi |
| [05-functional-training.md](05-functional-training.md) | Functional API, CNN có kết nối tắt, prefetch và TensorBoard | Chạy thử Milestone 3 bằng Rust và Python |
| [06-quality.md](06-quality.md) | Giới hạn số học, các trường hợp đối chiếu với TensorFlow và cách kiểm tra bản đóng gói | Trước khi phát hành hoặc sửa phép toán |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Quy trình cài đặt môi trường, lệnh build/test Rust & Python (`maturin`), chuẩn kiểm chứng đạo hàm và checklist trước khi push | Dùng hàng ngày khi phát triển & test |

---

## Trạng thái các Milestone

- [x] **Phase 1 — Core Foundation**: `Tensor`, broadcasting, `Backend` trait + `CpuBackend`, `GradientTape`, `Variable`, Keras `Sequential`, `tf-graph` IR, PyO3 bindings.
- [x] **Milestone 2 — Production Tensor & Autodiff Core**: `BFCAllocator` + Copy-on-Write, Multi-DType (8 kiểu `f16`/`bf16`..`bool`), Fancy Slicing & `boolean_mask`, `einsum` có vi phân, Higher-Order `GradientTape`, `custom_gradient`, `jacobian`, Forward-Mode `DualTensor` JVP, Python PEP-3118 Buffer Protocol + giải phóng GIL.
- [ ] **Milestone 3 — Modern Deep Learning & Data Pipeline** đang triển khai. Đã có [Functional API, prefetch và TensorBoard](05-functional-training.md). Xem [03-milestone-guides.md#milestone-3](03-milestone-guides.md#1-milestone-3--modern-deep-learning--data-pipeline).
- [ ] **Milestone 4 — GPU Acceleration & Graph Compiler**: Xem [03-milestone-guides.md#milestone-4](03-milestone-guides.md#2-milestone-4--gpu-acceleration--graph-compiler-mini-xla).
- [ ] **Milestone 5 — Ecosystem, Quantization & Distributed**: Xem [03-milestone-guides.md#milestone-5](03-milestone-guides.md#3-milestone-5--ecosystem-quantization--distributed).
