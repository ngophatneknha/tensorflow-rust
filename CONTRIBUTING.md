# Đóng góp cho tensorflow-rust

## Quick start for contributors

Issues and pull requests are welcome in English or Vietnamese. Start with a
small failing example using synthetic data. Include shapes, dtypes, expected
values and the command used to reproduce it. For a security report, follow
[the private reporting instructions](SECURITY.md).

The commands below run from the repository root. Rust-only work needs stable Rust
and a native linker. For Python changes, activate a clean virtual environment
before building the wheel. The verifier replaces the copy in that environment.
Run the tests for the code you changed and describe any untested platforms in the PR.

Bạn có thể gửi báo lỗi hoặc pull request bằng tiếng Việt hay tiếng Anh. Với lỗi tính toán, ví dụ nhỏ gồm đầu vào, phép tính, kết quả mong đợi và kết quả thực tế giúp người khác tái hiện nhanh nhất. Hãy thay dữ liệu riêng tư bằng dữ liệu tổng hợp trước khi đăng.

## Thiết lập

Dùng Rust stable, trình liên kết phù hợp với hệ điều hành và Git. Nếu chỉ sửa phần Rust, có thể chạy các lệnh sau từ thư mục gốc mà không cần Python.

```sh
cargo test --locked --workspace
cargo test --locked -p tf-ml
cargo run --locked -p tf-rs --bin tf-tabular
cargo test --locked -p tf-rs --test contracts
cargo test --locked -p tf-rs --test numerics
cargo run --locked -p tf-rs --example residual_cnn
cargo doc --locked --workspace --exclude tf-python --no-deps
```

Tài liệu Rust được tạo ở `target/doc/tf_rs/index.html`. Các [ví dụ huấn luyện](crates/tf-rs/examples) chạy được bằng `cargo run --locked -p tf-rs --example <tên>`.

### Python

Dùng CPython 3.9–3.13 có development headers và môi trường ảo. Trên Windows, [script PowerShell](scripts/check.ps1) hỗ trợ chạy nhanh với Rust, Clippy, rustfmt và Python có sẵn.

```powershell
.\scripts\check.ps1 -Examples
```

Để kiểm tra đúng gói người dùng sẽ cài, tạo môi trường ảo riêng với `python -m venv .venv`. Kích hoạt bằng `source .venv/bin/activate` trên Linux/macOS hoặc `.\.venv\Scripts\Activate.ps1` trên PowerShell. Từ thư mục gốc, chạy:

```sh
python -m pip install "maturin>=1.9,<2" ruff pyright
maturin build --release --locked --manifest-path crates/tf-python/Cargo.toml -i python --out target/wheel
python scripts/check_wheel.py target/wheel
python -I crates/tf-python/examples/residual_cnn.py
```

Thư mục chỉ nên chứa một wheel đúng với Python đang chạy. Script kiểm tra nội dung gói, cài lại wheel vào môi trường ảo và chạy hai bộ test bằng Python ở chế độ cô lập. Nếu đổi phiên bản Python, dùng thư mục đầu ra mới. Khi sửa nhanh binding, có thể chạy `maturin develop --manifest-path crates/tf-python/Cargo.toml` từ gốc dự án.

### Trước khi gửi pull request

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
ruff check crates/tf-python scripts/check_wheel.py
ruff format --check crates/tf-python scripts/check_wheel.py
pyright -p crates/tf-python
git diff --check
```

Với bản Rust mặc định, chỉ cần chạy Cargo và Git. Khi thay đổi phần Python, chạy thêm `cargo clippy --locked -p tf-python --features bindings --all-targets -- -D warnings`, Ruff và Pyright. Tính năng `extension-module` bật phần kết nối PyO3 khi dựng wheel.

[CI](.github/workflows/ci.yml) kiểm tra trên Linux, Windows và macOS. Trên Ubuntu với Python 3.11, CI còn dựng lại wheel từ gói nguồn rồi đối chiếu trực tiếp với TensorFlow. Xem [hướng dẫn kiểm chứng](docs/06-quality.md) để chạy riêng phần này.

## Quy ước

1. Với bản sửa lỗi, thêm trường hợp tái hiện trên phiên bản cũ. Với phép toán khả vi mới, so sánh gradient với sai phân trung tâm bằng [numerical_grad](crates/tf-rs/tests/common/mod.rs). Dùng bước `1e-3` và sai số tuyệt đối tối đa `5e-3` ở điểm khả vi. Kiểm tra riêng điểm biên.
2. Dùng đầu vào cố định hoặc `tf_core::Rng::from_seed` riêng cho mỗi phép kiểm tra số học. Khi dùng bộ sinh chung trong bài kiểm thử khởi tạo layer, đảm bảo các test song song không thay đổi seed của nhau.
3. Giữ `tf-core` độc lập với autograd, mô hình, đồ thị và Python. Kiểm tra kiểu dữ liệu, shape, trục âm và các trường hợp lỗi qua API công khai.
4. Khi sửa Python, cập nhật chữ ký trong [tệp stub](crates/tf-python/python/tensorflow_rs/_tensorflow_rs.pyi) và ví dụ tương ứng. Nếu thay đổi hành vi, mô tả cách chuyển đổi trong pull request.
5. Giữ bản build, log, checkpoint và dữ liệu thử ngoài Git. Kiểm tra `git status --short` trước khi commit. Dùng Conventional Commits với các tiền tố như `fix:`, `feat:`, `test:`, `docs:` hoặc `perf:`.

Xem [cách mở rộng mã nguồn](docs/02-how-to-extend.md) để tìm vị trí thêm phép toán hay lớp mới.
