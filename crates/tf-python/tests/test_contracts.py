"""Public Python contracts. Runs on the installed wheel without NumPy."""

import unittest

import tensorflow_rs as tf


class PublicContracts(unittest.TestCase):
    def test_reduce_all_keepdims(self):
        x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = tf.reduce_mean(x, keepdims=True)
        self.assertEqual(y.shape, [1, 1])
        self.assertEqual(y.item(), 2.5)
        self.assertEqual(tape.gradient(y, x).to_list(), [[0.25] * 2] * 2)
        self.assertEqual(tf.reduce_sum(x, keepdims=True).to_list(), [[10.0]])

    def test_matmul_gradient_for_float_inputs(self):
        for dtype in ("float32", "float64"):
            x = tf.constant([[1.0, 2.0]], dtype=dtype)
            w = tf.constant([[2.0], [3.0]], dtype=dtype)
            for multiply in (tf.matmul, lambda a, b: a @ b, lambda a, b: a.matmul(b)):
                with self.subTest(dtype=dtype, multiply=multiply):
                    with tf.GradientTape() as tape:
                        tape.watch(x)
                        value = multiply(x, w)
                    self.assertEqual(value.item(), 8.0)
                    grad = tape.gradient(value, x)
                    self.assertIsNotNone(grad)
                    self.assertEqual(grad.to_list(), [[2.0, 3.0]])

    def test_invalid_layer_options_are_python_errors(self):
        layers = tf.keras.layers
        for spec in (
            layers.Dropout(1.0),
            layers.Dense(0, 3),
            layers.LayerNormalization(2, epsilon=-1),
            layers.Conv2D(1, 1, strides=(0, 1)),
            layers.MaxPool2D(pool_size=(0, 2)),
        ):
            with self.subTest(layer=type(spec).__name__):
                model = tf.keras.Sequential()
                with self.assertRaises(ValueError):
                    model.add(spec)
                model.add(layers.Dense(1, 1))
                self.assertEqual(model.count_params(), 2)

    def test_bad_fit_arguments_do_not_update_weights(self):
        model = tf.keras.Sequential([tf.keras.layers.Dense(1, 1)])
        before = [v.to_list() for v in model.trainable_variables]
        for options in (
            {"batch_size": 0},
            {"learning_rate": -1.0},
            {"learning_rate": float("nan")},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    model.fit([[1.0]], [[0.0]], epochs=1, **options)
                self.assertEqual([v.to_list() for v in model.trainable_variables], before)

    def test_binary_classification_and_target_shapes(self):
        model = tf.keras.Sequential()
        xs = [[0.1], [0.9]]
        self.assertEqual(model.evaluate_accuracy(xs, [0.0, 1.0]), 1.0)
        self.assertAlmostEqual(model.fit(xs, [0.0, 1.0], epochs=1)[0], 0.01)
        with self.assertRaisesRegex(RuntimeError, "Shape mismatch"):
            model.fit(xs, [[1.0, 2.0], [3.0, 4.0]], epochs=1)


if __name__ == "__main__":
    unittest.main()
