"""Public Python contracts. Runs on the installed wheel without NumPy."""

import array
import json
import tempfile
import unittest
from pathlib import Path

import tensorflow_rs as tf


class PublicContracts(unittest.TestCase):
    def test_nested_sequences_and_cycles(self):
        self.assertEqual(tf.constant(((1, 2), (3, 4))).shape, [2, 2])
        self.assertEqual(tf.constant(range(3)).to_list(), [0, 1, 2])
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(ValueError, "nesting"):
            tf.constant(cyclic)

    def test_integer_roundtrip(self):
        values = [-(2**63), -(2**53 + 1), 2**53 + 1, 2**63 - 1]
        data = array.array("q", values)
        for tensor in (tf.constant([values], dtype="int64"), tf.constant(data).reshape([1, 4])):
            self.assertEqual(tensor.to_bytes(), data.tobytes())
            self.assertEqual(tensor.to_list(), [values])
            self.assertEqual(tensor[0, ::-1].to_list(), values[::-1])
            self.assertIs(type(tensor[0, 2].item()), int)
            self.assertEqual(tensor[0, 2].item(), values[2])
        self.assertEqual(tf.constant([2**24 + 1], dtype="int32").to_list(), [2**24 + 1])
        self.assertIs(tf.constant(True).item(), True)
        self.assertEqual(tf.Variable(values[2], dtype="int64").item(), values[2])
        with self.assertRaises(OverflowError):
            tf.constant(2**63, dtype="int64")

    def test_integer_operators_with_python_scalars(self):
        n = 2**53 + 1
        x = tf.constant([n], dtype="int64")
        self.assertEqual((-x).item(), -n)
        self.assertEqual((x**1).item(), n)
        self.assertEqual((x + 2).item(), n + 2)
        self.assertEqual((n + 2 - x).item(), 2)
        self.assertEqual((x > n - 1).to_list(), [True])
        with self.assertRaises(RuntimeError):
            _ = x * x

    def test_invalid_save_keeps_last_checkpoint(self):
        model = tf.keras.Sequential([tf.keras.layers.Dense(1, 1)])
        kernel, bias = model.trainable_variables
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.json"
            model.save_weights(str(path))
            kernel.assign([[3.0]])
            model.save_weights(str(path))
            saved = path.read_bytes()
            bias.assign([float("nan")])
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                model.save_weights(str(path))
            self.assertEqual(path.read_bytes(), saved)
            model.load_weights(str(path))
            self.assertEqual(model.predict([[2.0]]).item(), 6.0)
            self.assertEqual(list(path.parent.iterdir()), [path])
            with self.assertRaises(RuntimeError):
                model.save_weights(directory)
            self.assertEqual(path.read_bytes(), saved)

    def test_invalid_load_preserves_all_weights(self):
        model = tf.keras.Sequential([tf.keras.layers.Dense(1, 1)])
        kernel, bias = model.trainable_variables
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.json"
            model.save_weights(str(path))
            saved = path.read_bytes()
            kernel.assign([[4.0]])
            bias.assign([1.0])
            for key, value in (("name", "other/bias"), ("shape", [2**63, 4]), ("values", [])):
                doc = json.loads(saved)
                last = doc["variables"][-1]
                if key == "name":
                    last[0] = value
                else:
                    last[1][key] = value
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    model.load_weights(str(path))
                self.assertEqual(model.predict([[2.0]]).item(), 9.0)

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
