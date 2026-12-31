"""End-to-end test suite for the Rust-backed `tensorflow_rs` Python package."""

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


def test_gradient_tape():
    x = tf.Variable(3.0, name="x")
    with tf.GradientTape() as tape:
        y = x * x + 2.0 * x + 1.0
    grad = tape.gradient(y, x)
    assert math.isclose(grad.item(), 8.0, rel_tol=1e-4)

    # Persistent tape with multiple outputs
    a = tf.Variable(2.0)
    with tf.GradientTape(persistent=True) as ptape:
        u = a ** 3.0
        v = a * 5.0
    assert math.isclose(ptape.gradient(u, a).item(), 12.0, rel_tol=1e-4)
    assert math.isclose(ptape.gradient(v, a).item(), 5.0, rel_tol=1e-4)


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
    test_gradient_tape()
    test_keras_sequential_xor()
    print("All Python tensorflow_rs tests PASSED!")
