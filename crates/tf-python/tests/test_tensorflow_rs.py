"""End-to-end test suite for the Rust-backed `tensorflow_rs` Python package (Phase 1 + Milestone 2)."""

import array
import math
import tensorflow_rs as tf


def test_tensor_ops_and_broadcasting():
    a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = tf.constant([10.0, 20.0, 30.0])
    c = a + b
    assert c.shape == [2, 3]
    assert c.to_list() == [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]

    m = tf.matmul(a, tf.transpose(a))
    assert m.shape == [2, 2]
    assert m.to_list() == [[14.0, 32.0], [32.0, 77.0]]


def test_multi_dtype_and_buffer_protocol():
    # Native 64-bit precision
    big = tf.constant([1e15], dtype="float64")
    one = tf.constant([1.0], dtype="float64")
    diff = (big + one) - big
    assert diff.dtype == "float64"
    assert math.isclose(diff.item(), 1.0, abs_tol=1e-9)

    # Casting across f16 / bf16 / i64 / bool
    x = tf.constant([1.5, -2.25, 0.0])
    assert x.cast("float16").dtype == "float16"
    assert x.cast("bfloat16").dtype == "bfloat16"
    assert x.cast("int64").dtype == "int64"
    assert x.cast("bool").to_list() == [True, True, False]

    # PEP-3118 zero-boxing buffer protocol import via stdlib array.array & memoryview
    arr_f32 = array.array("f", [1.0, 2.0, 3.0, 4.0])
    t_buf = tf.constant(arr_f32).reshape([2, 2])
    assert t_buf.dtype == "float32"
    assert t_buf.to_list() == [[1.0, 2.0], [3.0, 4.0]]

    arr_f64 = array.array("d", [10.5, 20.25])
    t_f64 = tf.constant(memoryview(arr_f64))
    assert t_f64.dtype == "float64"
    assert t_f64.to_list() == [10.5, 20.25]


def test_fancy_slicing_and_boolean_mask():
    t = tf.constant([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]])

    # Slice with negative step and None (NewAxis)
    s = t[1:3, ::-2, None]
    assert s.shape == [2, 2, 1]
    assert s.to_list() == [[[7.0], [5.0]], [[11.0], [9.0]]]

    # Ellipsis + negative index
    assert t[..., -1].to_list() == [3.0, 7.0, 11.0]

    # Boolean masking via operator >
    v = tf.constant([1.0, 5.0, 2.0, 8.0, 3.0])
    masked = v[v > 3.0]
    assert masked.to_list() == [5.0, 8.0]


def test_einsum_and_autodiff():
    q = tf.Variable([[[[1.0, 2.0], [3.0, 4.0]]]])  # [1, 1, 2, 2]
    k = tf.Variable([[[[5.0, 6.0], [7.0, 8.0]]]])  # [1, 1, 2, 2]
    with tf.GradientTape() as tape:
        scores = tf.einsum("bhqd,bhkd->bhqk", q, k)
        loss = scores.sum()
    dq, dk = tape.gradient(loss, [q, k])
    assert scores.shape == [1, 1, 2, 2]
    assert scores.to_list() == [[[[17.0, 23.0], [39.0, 53.0]]]]
    assert dq.shape == [1, 1, 2, 2]
    assert dk.shape == [1, 1, 2, 2]


def test_higher_order_gradient_tape_and_jacobian():
    # 1st order + 2nd order + 3rd order on y = x^3 at x = 3.0
    x = tf.Variable(3.0, name="x")
    with tf.GradientTape() as tape3:
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape1:
                y = x ** 3.0
            dy_dx = tape1.gradient(y, x)
        d2y_dx2 = tape2.gradient(dy_dx, x)
    d3y_dx3 = tape3.gradient(d2y_dx2, x)

    assert math.isclose(dy_dx.item(), 27.0, rel_tol=1e-4)
    assert math.isclose(d2y_dx2.item(), 18.0, rel_tol=1e-4)
    assert math.isclose(d3y_dx3.item(), 6.0, rel_tol=1e-4)

    # Full Jacobian
    v = tf.constant([2.0, 5.0])
    w = tf.constant([[1.0, 3.0], [2.0, -1.0]])
    with tf.GradientTape() as jtape:
        jtape.watch(v)
        out = ((v.reshape([1, 2]) @ w) ** 2.0).reshape([2])
    jac = jtape.jacobian(out, v)
    assert jac.shape == [2, 2]
    assert jac.to_list() == [[24.0, 48.0], [6.0, -2.0]]


def test_forward_mode_jvp_and_allocator_stats():
    dx = tf.autodiff.DualTensor(3.0, 1.0)
    dy = dx ** 3.0  # primal=27, jvp=3*3^2=27
    assert math.isclose(dy.primal.item(), 27.0, rel_tol=1e-4)
    assert math.isclose(dy.jvp.item(), 27.0, rel_tol=1e-4)

    stats = tf.allocator_stats()
    assert "pool_hits" in stats and "bytes_in_use" in stats


def test_keras_sequential_xor():
    tf.random.set_seed(42)
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    Y = [[0.0], [1.0], [1.0], [0.0]]

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(2, 8, activation="tanh"),
        tf.keras.layers.Dense(8, 1, activation="sigmoid"),
    ])
    assert model.count_params() == 2 * 8 + 8 + 8 * 1 + 1
    model.compile(optimizer="adam", loss="mse", learning_rate=0.05)
    losses = model.fit(X, Y, epochs=400, batch_size=4, shuffle=False)
    assert losses[-1] < 0.02, f"XOR did not converge: {losses[-1]}"

    preds = [row[0] for row in model.predict(X).to_list()]
    assert preds[0] < 0.2 and preds[1] > 0.8 and preds[2] > 0.8 and preds[3] < 0.2


if __name__ == "__main__":
    test_tensor_ops_and_broadcasting()
    test_multi_dtype_and_buffer_protocol()
    test_fancy_slicing_and_boolean_mask()
    test_einsum_and_autodiff()
    test_higher_order_gradient_tape_and_jacobian()
    test_forward_mode_jvp_and_allocator_stats()
    test_keras_sequential_xor()
    print("All Python tensorflow_rs Phase 1 + Milestone 2 tests PASSED!")
