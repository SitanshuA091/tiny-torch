import math

from tinytorch.nn.modules import Module
from tinytorch.tensor import Tensor


def _validate_input(x: Tensor) -> None:
    """Ensure an activation receives a Tensor"""
    if not isinstance(x, Tensor):
        raise TypeError("Activation input must be a Tensor.")


def _map_values(data, fn):
    """Apply a function recursively to every scalar in nested data"""
    if isinstance(data, (list, tuple)):
        return [_map_values(item, fn) for item in data]

    return float(fn(float(data)))


def _zip_values(left, right, fn):
    """Apply a function recursively to matching nested structures."""
    left_data = left.data if isinstance(left, Tensor) else left
    right_data = right.data if isinstance(right, Tensor) else right

    if isinstance(left_data, (list, tuple)) and isinstance(right_data, (list, tuple)):
        if len(left_data) != len(right_data):
            raise ValueError("Tensor structures must have matching shapes.")

        return [_zip_values(a, b, fn) for a, b in zip(left_data, right_data)]

    if isinstance(left_data, (list, tuple)) or isinstance(right_data, (list, tuple)):
        raise ValueError("Tensor structures must have matching shapes.")

    return float(fn(float(left_data), float(right_data)))


def _elementwise_output(x, output_data, derivative_data, operation):
    """
    Build an elementwise activation Tensor and attach its backward pass.
    derivative_data stores the local derivative of the activation
    """
    output = Tensor(
        output_data,
        requires_grad=x.requires_grad,
        dtype=float,
        _children=(x,),
        _op=operation,
    )

    def _backward():
        if output.grad is None or not x.requires_grad:
            return

        input_grad = _zip_values(
            output.grad,
            derivative_data,
            lambda grad, derivative: grad * derivative,
        )
        x._add_grad(input_grad)

    output._backward = _backward
    return output


class ReLU(Module):
    """
    Rectified Linear Unit.
    ReLU(x) = max(0, x)
    Its derivative is 1 for x > 0 and 0 otherwise
    """

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x)

        output_data = _map_values(x.data, lambda value: max(0.0, value))
        derivative_data = _map_values(
            x.data,
            lambda value: 1.0 if value > 0.0 else 0.0,
        )

        return _elementwise_output(
            x,
            output_data,
            derivative_data,
            operation="relu",
        )


class Sigmoid(Module):
    """
    Sigmoid activation.
    sigmoid(x) = 1 / (1 + exp(-x))
    Uses a numerically stable implementation to avoid overflow
    """

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            exp_value = math.exp(-value)
            return 1.0 / (1.0 + exp_value)

        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x)

        output_data = _map_values(x.data, self._sigmoid)

        # sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
        derivative_data = _map_values(
            output_data,
            lambda value: value * (1.0 - value),
        )
        return _elementwise_output(
            x,
            output_data,
            derivative_data,
            operation="sigmoid",
        )


class Tanh(Module):
    """
    Hyperbolic tangent activation.
    tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    Its derivative is 1 - tanh(x)^2
    """

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x)

        output_data = _map_values(x.data, math.tanh)

        # tanh'(x) = 1 - tanh(x)^2
        derivative_data = _map_values(
            output_data,
            lambda value: 1.0 - value**2,
        )

        return _elementwise_output(
            x,
            output_data,
            derivative_data,
            operation="tanh",
        )


def _map_last_axis(data, ndim: int, fn):
    """
    Apply fn to vectors along the final dimension.
    For a 2D tensor, this processes each row independently
    """
    if ndim == 1:
        return fn(data)

    return [_map_last_axis(item, ndim - 1, fn) for item in data]


def _softmax_vector(values):
    """Compute numerically stable softmax for a single vector"""
    if not values:
        raise ValueError("Softmax cannot operate on an empty dimension.")

    values = [float(value) for value in values]
    max_value = max(values)

    # Handle positive infinity without producing inf - inf.
    if max_value == math.inf:
        count = sum(value == math.inf for value in values)
        return [1.0 / count if value == math.inf else 0.0 for value in values]

    # If every value is negative infinity, distribute probability equally.
    if max_value == -math.inf:
        probability = 1.0 / len(values)
        return [probability] * len(values)

    exponentials = [math.exp(value - max_value) for value in values]
    total = sum(exponentials)

    return [value / total for value in exponentials]


def _softmax_backward_vector(grad, probabilities):
    """
    Vector-Jacobian product for softmax.
    Given upstream gradient g and probabilities y:
    dx_i = y_i * (g_i - sum(g_j * y_j))
    """
    dot_product = sum(
        float(g) * float(probability) for g, probability in zip(grad, probabilities)
    )

    return [
        float(probability) * (float(g) - dot_product)
        for g, probability in zip(grad, probabilities)
    ]


class Softmax(Module):
    """
    Softmax activation along the final tensor dimension.
    Each vector is normalized independently.
    """

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x)

        if x.ndim == 0:
            raise ValueError("Softmax requires a tensor with at least 1 dimension.")

        if x.shape[-1] == 0:
            raise ValueError("Softmax cannot operate on an empty dimension.")

        output_data = _map_last_axis(
            x.data,
            x.ndim,
            _softmax_vector,
        )

        output = Tensor(
            output_data,
            requires_grad=x.requires_grad,
            dtype=float,
            _children=(x,),
            _op="softmax",
        )

        def softmax_backward(probabilities, grad, ndim):
            if ndim == 1:
                return _softmax_backward_vector(grad, probabilities)

            return [
                softmax_backward(probability, upstream, ndim - 1)
                for probability, upstream in zip(probabilities, grad)
            ]

        def _backward():
            if output.grad is None or not x.requires_grad:
                return

            input_grad = softmax_backward(
                output.data,
                output.grad,
                x.ndim,
            )
            x._add_grad(input_grad)

        output._backward = _backward
        return output


class Identity(Module):
    """
    Identity / linear activation.
    Returns the input unchanged:
        f(x) = x
    No additional Tensor or computation-graph node is created.
    """

    def forward(self, x: Tensor) -> Tensor:
        _validate_input(x)
        return x


# Convenient aliases: h or H relu or ReLu..
Linear = Identity
TanH = Tanh

__all__ = [
    "ReLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "TanH",
    "Identity",
    "Linear",
]
