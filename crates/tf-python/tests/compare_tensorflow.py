"""Optional numerical checks. Run explicitly with both Python packages installed."""

import unittest

import numpy as np
import tensorflow as reference
import tensorflow_rs as candidate


class TensorFlowParity(unittest.TestCase):
    def check_operation(self, fn, *arrays):
        def evaluate(lib):
            args = [lib.constant(a) for a in arrays]
            with lib.GradientTape() as tape:
                for arg in args:
                    tape.watch(arg)
                output = fn(lib, *args)
                # An asymmetric upstream gradient catches transposed or reordered VJPs.
                shape = list(output.shape)
                weights = np.linspace(-0.9, 1.2, int(np.prod(shape)), dtype="float32")
                loss = lib.reduce_sum(output * lib.constant(weights.reshape(shape)))
            return [output, *tape.gradient(loss, args)]

        expected = evaluate(reference)
        actual = evaluate(candidate)
        self.assertEqual(len(actual), len(expected))
        for i, (a, b) in enumerate(zip(actual, expected)):
            with self.subTest(result=i):
                self.assertIsNotNone(a)
                self.assertEqual(list(a.shape), list(b.shape))
                np.testing.assert_allclose(
                    a.numpy(), b.numpy(), rtol=2e-5, atol=2e-6, equal_nan=False
                )

    def setUp(self):
        self.rng = np.random.default_rng(731)

    def data(self, *shape):
        return self.rng.normal(size=shape).astype("float32")

    def test_batched_matmul_and_broadcast_bias(self):
        self.check_operation(
            lambda lib, x, w, b: lib.matmul(x, w) + b,
            self.data(2, 1, 3, 4),
            self.data(1, 5, 4, 2),
            self.data(2),
        )

    def test_reduction_and_nonfinal_softmax(self):
        self.check_operation(
            lambda lib, x: lib.reduce_mean(lib.nn.softmax(x, axis=1), axis=-1, keepdims=True),
            self.data(2, 5, 3) * 8,
        )

    def test_slice_and_duplicate_concat_operand(self):
        self.check_operation(
            lambda lib, x: lib.concat([x[:, ::-2], x[:, 1:3], x[:, ::-2]], axis=-1),
            self.data(3, 7),
        )

    def test_attention_scores(self):
        self.check_operation(
            lambda lib, q, k: lib.einsum("bhqd,bhkd->bhqk", q, k),
            self.data(2, 3, 4, 5),
            self.data(2, 3, 6, 5),
        )

    def test_residual_branch(self):
        self.check_operation(
            lambda lib, x, w: lib.nn.relu(x + lib.matmul(x, w)),
            self.data(4, 3),
            self.data(3, 3),
        )

    def test_binary_logits_train_step(self):
        x = np.array([[1000.0], [-1000.0], [0.0], [3.0]], dtype=np.float32)
        labels = np.array([[0.0], [1.0], [0.0], [1.0]], dtype=np.float32)
        w = reference.Variable([[1.0]])
        b = reference.Variable([0.0])
        with reference.GradientTape() as tape:
            logits = reference.matmul(x, w) + b
            ref_loss = reference.reduce_mean(
                reference.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits)
            )
        grads = tape.gradient(ref_loss, [w, b])
        model = candidate.keras.Sequential([candidate.keras.layers.Dense(1, 1)])
        for var, ref in zip(model.trainable_variables, (w, b)):
            var.assign(ref.numpy())
        losses = model.fit(
            x,
            labels,
            loss="bce_logits",
            optimizer="sgd",
            learning_rate=0.001,
            epochs=1,
            shuffle=False,
        )
        np.testing.assert_allclose(losses[0], ref_loss.numpy(), rtol=1e-6)
        for actual, start, grad in zip(model.trainable_variables, (w, b), grads):
            np.testing.assert_allclose(
                actual.read_value().numpy(), (start - 0.001 * grad).numpy(), atol=1e-6
            )


if __name__ == "__main__":
    print("TensorFlow reference", reference.__version__)
    unittest.main(verbosity=2)
