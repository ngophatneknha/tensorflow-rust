"""CPU tensors and automatic differentiation in Rust (`tensorflow_rs`)."""

from __future__ import annotations

from typing import Generic, TypeVar

from ._tensorflow_rs import (
    DualTensor,
    GradientTape,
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
from ._tensorflow_rs import FunctionalModel as _RustFunctional
from ._tensorflow_rs import Sequential as _RustSequential
from ._tensorflow_rs import SymbolicNode as _SymbolicNode
from ._tensorflow_rs import concat as _concat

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


def Input(shape):
    """Declare sample dimensions without the batch axis."""
    return _SymbolicNode(list(shape))


def concat(values, axis):
    values = list(values)
    if any(isinstance(v, _SymbolicNode) for v in values):
        return _SymbolicNode.concat(values, axis)
    return _concat(values, axis)


class Add:
    def __call__(self, inputs):
        if len(inputs) < 2 or not all(isinstance(x, _SymbolicNode) for x in inputs):
            raise ValueError("Add expects at least two symbolic inputs")
        result = inputs[0]
        for x in inputs[1:]:
            result = result + x
        return result


class Concatenate:
    def __init__(self, axis=-1):
        self.axis = axis

    def __call__(self, inputs):
        return concat(inputs, self.axis)


class _LayerSpec:
    _shared = None

    def __call__(self, x):
        if not isinstance(x, _SymbolicNode):
            raise TypeError("Expected a symbolic node from tf.keras.Input or another layer")
        if self._shared is None:
            # Reuse Sequential's layer factories, then share this instance across calls.
            builder = _RustSequential()
            self.attach(builder)
            self._shared = builder.take_layer()
        return x.apply(self._shared)

    def attach(self, seq: _RustSequential):
        raise NotImplementedError


class Activation(_LayerSpec):
    def __init__(self, activation):
        self.activation = activation

    def attach(self, seq):
        seq.add_activation(self.activation)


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


_Backend = TypeVar("_Backend", _RustSequential, _RustFunctional)


class _ModelBase(Generic[_Backend]):
    _inner: _Backend

    def _inputs(self, x):
        return x

    def _targets(self, y):
        return y

    def _outputs(self, outputs):
        return outputs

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
        return self._outputs(self._inner(self._inputs(x), training=training))

    def predict(self, x):
        return self._outputs(self._inner.predict(self._inputs(x)))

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
        prefetch=0,
        log_dir=None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if prefetch < 0:
            raise ValueError("prefetch must be nonnegative")
        return self._inner.fit(
            self._inputs(x),
            self._targets(y),
            loss=loss or self._loss,
            optimizer=optimizer or self._optimizer,
            learning_rate=learning_rate if learning_rate is not None else self._lr,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            verbose=verbose,
            prefetch=prefetch,
            log_dir=None if log_dir is None else str(log_dir),
        )

    def save_weights(self, path: str):
        self._inner.save_weights(path)

    def load_weights(self, path: str):
        self._inner.load_weights(path)


class Sequential(_ModelBase[_RustSequential]):
    """Keras-style Sequential model backed by Rust (releases GIL during fit/predict)."""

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

    def evaluate_accuracy(self, x, y) -> float:
        return self._inner.evaluate_accuracy(x, y)


class Model(_ModelBase[_RustFunctional]):
    """Functional graph. Pass a list or tuple to declare multiple inputs or outputs."""

    def __init__(self, inputs, outputs):
        self._single_input = isinstance(inputs, _SymbolicNode)
        self._single_output = isinstance(outputs, _SymbolicNode)
        self._inner = _RustFunctional(self._inputs(inputs), self._targets(outputs))
        self.compile()

    def _inputs(self, x):
        return [x] if self._single_input else x

    def _targets(self, y):
        return [y] if self._single_output else y

    def _outputs(self, outputs):
        return outputs[0] if self._single_output else outputs


class _LayersNamespace:
    Activation = Activation
    Add = Add
    Concatenate = Concatenate
    Dense = Dense
    Conv2D = Conv2D
    MaxPool2D = MaxPool2D
    Flatten = Flatten
    Dropout = Dropout
    LayerNormalization = LayerNormalization


class _KerasNamespace:
    Input = staticmethod(Input)
    Model = Model
    Sequential = Sequential
    layers = _LayersNamespace


random = _RandomNamespace()
nn = _NNNamespace()
autodiff = _AutodiffNamespace()
keras = _KerasNamespace()

__all__ = [
    "DualTensor",
    "GradientTape",
    "Tensor",
    "Variable",
    "allocator_stats",
    "autodiff",
    "boolean_mask",
    "cast",
    "concat",
    "constant",
    "einsum",
    "keras",
    "matmul",
    "newaxis",
    "nn",
    "ones",
    "random",
    "reduce_mean",
    "reduce_sum",
    "reshape",
    "transpose",
    "zeros",
]
