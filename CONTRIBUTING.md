# Hướng dẫn Phát triển & Đóng góp (`CONTRIBUTING.md`)

Tài liệu này tóm tắt môi trường, các lệnh build/test hằng ngày và tiêu chuẩn chất lượng khi bạn tiếp tục phát triển `tensorflow-rust`.

---

## 1. Yêu cầu môi trường

* **Rust**: bản stable (`rustc >= 1.80`, khuyến nghị mới nhất qua `rustup`)
* **Python** *(nếu làm việc với `tf-python`)*: Python >= 3.9 kèm development headers (`python3-dev` trên Ubuntu/Debian)
* **Maturin** *(tùy chọn, để cài package Python editable hoặc build wheel)*: `pip install maturin`

---

## 2. Các lệnh thường dùng

### Kiểm tra biên dịch & chạy test Rust
```bash
# Kiểm tra toàn bộ crate Rust (không yêu cầu link libpython)
cargo check --workspace --exclude tf-python

# Chạy toàn bộ unit & integration tests (bao gồm numerical gradient checks)
cargo test --workspace --exclude tf-python

# Chạy 1 test cụ thể
cargo test -p tf-rs test_higher_order_gradient_tape

# Chạy các ví dụ huấn luyện (nên thêm --release khi benchmark tốc độ)
cargo run --release -p tf-rs --example linear_regression
cargo run --release -p tf-rs --example xor
cargo run --release -p tf-rs --example mlp_classifier
```

### Build & chạy test Python bindings (`tf-python`)
**Cách 1 — Nhanh (không cần `maturin`):**
```bash
cargo build -p tf-python --features extension-module
cp target/debug/lib_tensorflow_rs.so crates/tf-python/python/tensorflow_rs/_tensorflow_rs.so
PYTHONPATH=crates/tf-python/python python3 crates/tf-python/tests/test_tensorflow_rs.py
rm -f crates/tf-python/python/tensorflow_rs/_tensorflow_rs.so
```

**Cách 2 — Cài đặt chuẩn vào virtualenv bằng `maturin`:**
```bash
cd crates/tf-python
maturin develop --release
python3 tests/test_tensorflow_rs.py
```

### Kiểm tra chất lượng code (Formatting & Lint)
```bash
cargo fmt --all -- --check
cargo clippy --workspace --exclude tf-python --all-targets -- -D warnings
```

---

## 3. Quy ước & Tiêu chuẩn bắt buộc khi viết tính năng mới

1. **Không để cảnh báo biên dịch (`0 warnings`)**: Mọi crate phải biên dịch sạch không có warning.
2. **Mọi Op khả vi mới PHẢI có Numerical Gradient Check**: Dùng helper `numerical_grad` trong `crates/tf-rs/tests/integration_tests.rs` với sai phân trung tâm (`eps = 1e-3`) để kiểm chứng VJP khớp sai số `<= 5e-3`.
3. **Giữ ranh giới phụ thuộc crate sạch sẽ**:
   * `tf-core` không bao giờ phụ thuộc vào `tf-autograd`, `tf-nn`, `tf-graph` hay `pyo3`.
   * Giữ `tf-core` minimal-dependency để sau này dễ biên dịch ra `wasm32` / embedded.
4. **Dọn file build tạm trước khi commit**: Không commit file `.so`, `.pyd`, `.dylib` hay file checkpoint tạm (`.gitignore` đã chặn sẵn nhưng hãy kiểm tra `git status` trước khi push).
5. **Quy ước Commit Message (Conventional Commits)**:
   * `feat: ...` — thêm tính năng / op / layer / backend mới
   * `fix: ...` — sửa lỗi logic hoặc gradient
   * `perf: ...` — tối ưu SIMD / bộ nhớ / GEMM / fusion
   * `docs: ...` — cập nhật tài liệu
   * `test: ...` — bổ sung test & benchmark
