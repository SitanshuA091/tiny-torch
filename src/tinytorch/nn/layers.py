import math
import random

from tinytorch.nn.modules import Module
from tinytorch.tensor import Tensor
from tinytorch.utils.initialization import xavier_uniform, zeros


class Linear(Module):
    """
    Fully connected layer.

    Computes:
        output = input @ weight + bias

    Supports:
        - 1D input: (in_features,)
        - 2D input: (batch_size, in_features)
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()

        if not isinstance(in_features, int) or isinstance(in_features, bool):
            raise TypeError("in_features must be an integer.")

        if not isinstance(out_features, int) or isinstance(out_features, bool):
            raise TypeError("out_features must be an integer.")

        if in_features <= 0 or out_features <= 0:
            raise ValueError("Feature dimensions must be positive.")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.in_features = in_features
        self.out_features = out_features

        self.weight = xavier_uniform(
            (in_features, out_features),
            requires_grad=True,
        )

        self.bias = zeros((out_features,), requires_grad=True) if bias else None

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Linear input must be a Tensor.")

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input features, got {x.shape[-1]}."
            )

        if x.ndim not in (1, 2):
            raise ValueError("Linear supports only 1D or 2D inputs.")

        squeeze_output = x.ndim == 1

        if squeeze_output:
            batched = Tensor(
                [x.data],
                requires_grad=x.requires_grad,
                dtype=x.dtype,
                _children=(x,),
                _op="unsqueeze",
            )

            def backward():
                if batched.grad is not None and x.requires_grad:
                    x._add_grad(batched.grad[0])

            batched._backward = backward
            x = batched

        output = x @ self.weight

        if self.bias is not None:
            output = output + self.bias

        if squeeze_output:
            squeezed = Tensor(
                output.data[0],
                requires_grad=output.requires_grad,
                dtype=output.dtype,
                _children=(output,),
                _op="squeeze",
            )

            def backward():
                if squeezed.grad is not None:
                    output._add_grad([squeezed.grad])

            squeezed._backward = backward
            return squeezed

        return output


class Flatten(Module):
    """
    Flatten dimensions from start_dim onward.

    By default, preserves the batch dimension.

    Example:
        (32, 3, 28, 28) -> (32, 2352)
    """

    def __init__(self, start_dim=1):
        super().__init__()

        if not isinstance(start_dim, int) or isinstance(start_dim, bool):
            raise TypeError("start_dim must be an integer.")

        if start_dim < 0:
            raise ValueError("start_dim cannot be negative.")

        self.start_dim = start_dim

    @staticmethod
    def _flatten(data):
        if not isinstance(data, (list, tuple)):
            return [data]

        result = []

        for item in data:
            result.extend(Flatten._flatten(item))

        return result

    @staticmethod
    def _reshape(values, shape):
        iterator = iter(values)

        def build(dimensions):
            if not dimensions:
                return next(iterator)

            return [build(dimensions[1:]) for _ in range(dimensions[0])]

        return build(shape)

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Flatten input must be a Tensor.")

        if self.start_dim >= x.ndim:
            return x

        original_shape = x.shape

        flattened_size = math.prod(original_shape[self.start_dim :])

        output_shape = original_shape[: self.start_dim] + (flattened_size,)

        output_data = self._reshape(
            self._flatten(x.data),
            output_shape,
        )

        output = Tensor(
            output_data,
            requires_grad=x.requires_grad,
            dtype=x.dtype,
            _children=(x,),
            _op="flatten",
        )

        def backward():
            if output.grad is None or not x.requires_grad:
                return

            restored = self._reshape(
                self._flatten(output.grad),
                original_shape,
            )

            x._add_grad(restored)

        output._backward = backward

        return output


class Dropout(Module):
    """
    Inverted dropout regularization.

    Randomly zeros elements during training and scales
    the remaining elements by 1 / (1 - p).
    """

    def __init__(self, p=0.5):
        super().__init__()

        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise TypeError("p must be a number.")

        if not math.isfinite(p) or not 0 <= p < 1:
            raise ValueError("p must satisfy 0 <= p < 1.")

        self.p = float(p)

    @staticmethod
    def _apply_mask(data, mask):
        if isinstance(data, (list, tuple)):
            return [Dropout._apply_mask(x, m) for x, m in zip(data, mask)]

        return data * mask

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Dropout input must be a Tensor.")

        if not self.training or self.p == 0:
            return x

        keep_prob = 1.0 - self.p

        def generate_mask(data):
            if isinstance(data, (list, tuple)):
                return [generate_mask(item) for item in data]

            return 1.0 / keep_prob if random.random() < keep_prob else 0.0

        mask = generate_mask(x.data)

        output = Tensor(
            self._apply_mask(x.data, mask),
            requires_grad=x.requires_grad,
            dtype=float,
            _children=(x,),
            _op="dropout",
        )

        def backward():
            if output.grad is None or not x.requires_grad:
                return

            x._add_grad(self._apply_mask(output.grad, mask))

        output._backward = backward

        return output
