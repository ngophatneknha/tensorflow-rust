"""TensorFlow reimplemented in pure Rust (`tensorflow_rs`)."""

from ._tensorflow_rs import (
    DualTensor,
    GradientTape,
    Sequential as _RustSequential,
    Tensor,
    Variable,
    allocator_stats,
    boolean_mask,
    cast,
    constant,
    einsum,
    matmul,
    ones,
    random_normal,
    random_uniform,
    relu,
    set_seed,
    sigmoid,
    softmax,
    zeros,
)

newaxis = None


def reduce_sum(x, axis=None, keepdims=False):
    t = x if isinstance(x, Tensor) else constant(x)
    return t.sum(axis=axis, keepdims=keepdims)


def reduce_mean(x, axis=None, keepdims=False):
    t = x if isinstance(x, Tensor) else constant(x)
    return t.mean(axis=axis, keepdims=keepdims)


def reshape(x, shape):
    t = x if isinstance(x, Tensor) else constant(x)
    return t.reshape(list(shape))


def transpose(x):
    t = x if isinstance(x, Tensor) else constant(x)
    return t.transpose()


class _RandomNamespace:
    set_seed = staticmethod(set_seed)
    normal = staticmethod(random_normal)
    uniform = staticmethod(random_uniform)


class _NNNamespace:
    relu = staticmethod(relu)
    sigmoid = staticmethod(sigmoid)
    softmax = staticmethod(softmax)


class _AutodiffNamespace:
    DualTensor = DualTensor
    GradientTape = GradientTape


# ---- Keras-compatible Layer & Model Wrappers ----


class _LayerSpec:
    def attach(self, seq: _RustSequential):
        raise NotImplementedError


class Dense(_LayerSpec):
    def __init__(self, in_features: int, out_features: int, activation: str | None = None):
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation

    def attach(self, seq: _RustSequential):
        seq.add_dense(self.in_features, self.out_features, self.activation)


class Conv2D(_LayerSpec):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="VALID",
        activation: str | None = None,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.activation = activation

    def attach(self, seq: _RustSequential):
        seq.add_conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.strides,
            self.padding,
            self.activation,
        )


class MaxPool2D(_LayerSpec):
    def __init__(self, pool_size=(2, 2), strides=(2, 2), padding="VALID"):
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding

    def attach(self, seq: _RustSequential):
        seq.add_max_pool2d(self.pool_size, self.strides, self.padding)


class Flatten(_LayerSpec):
    def attach(self, seq: _RustSequential):
        seq.add_flatten()


class Dropout(_LayerSpec):
    def __init__(self, rate: float):
        self.rate = rate

    def attach(self, seq: _RustSequential):
        seq.add_dropout(self.rate)


class LayerNormalization(_LayerSpec):
    def __init__(self, features: int, epsilon: float = 1e-5):
        self.features = features
        self.epsilon = epsilon

    def attach(self, seq: _RustSequential):
        seq.add_layer_norm(self.features, self.epsilon)


class Sequential:
    """Keras-compatible Sequential model backed by Rust (releases GIL during fit/predict)."""

    def __init__(self, layers=None):
        self._inner = _RustSequential()
        self._loss = "mse"
        self._optimizer = "adam"
        self._lr = 0.001
        if layers:
            for layer in layers:
                self.add(layer)

    def add(self, layer: _LayerSpec):
        layer.attach(self._inner)
        return self

    def compile(self, optimizer="adam", loss="mse", learning_rate=0.001):
        self._optimizer = optimizer
        self._loss = loss
        self._lr = learning_rate

    def summary(self) -> str:
        return self._inner.summary()

    def count_params(self) -> int:
        return self._inner.count_params()

    @property
    def trainable_variables(self):
        return self._inner.trainable_variables()

    def __call__(self, x, training=False):
        return self._inner(x, training=training)

    def predict(self, x):
        return self._inner.predict(x)

    def fit(
        self,
        x,
        y,
        epochs=10,
        batch_size=32,
        shuffle=True,
        verbose=False,
        loss=None,
        optimizer=None,
        learning_rate=None,
    ):
        return self._inner.fit(
            x,
            y,
            loss=loss or self._loss,
            optimizer=optimizer or self._optimizer,
            learning_rate=learning_rate if learning_rate is not None else self._lr,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            verbose=verbose,
        )

    def evaluate_accuracy(self, x, y) -> float:
        return self._inner.evaluate_accuracy(x, y)

    def save_weights(self, path: str):
        self._inner.save_weights(path)

    def load_weights(self, path: str):
        self._inner.load_weights(path)


class _LayersNamespace:
    Dense = Dense
    Conv2D = Conv2D
    MaxPool2D = MaxPool2D
    Flatten = Flatten
    Dropout = Dropout
    LayerNormalization = LayerNormalization


class _KerasNamespace:
    Sequential = Sequential
    layers = _LayersNamespace


random = _RandomNamespace()
nn = _NNNamespace()
autodiff = _AutodiffNamespace()
keras = _KerasNamespace()

__all__ = [
    "Tensor",
    "Variable",
    "GradientTape",
    "DualTensor",
    "constant",
    "cast",
    "zeros",
    "ones",
    "matmul",
    "einsum",
    "boolean_mask",
    "allocator_stats",
    "reduce_sum",
    "reduce_mean",
    "reshape",
    "transpose",
    "newaxis",
    "random",
    "nn",
    "autodiff",
    "keras",
]
