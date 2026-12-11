import math

import pytest

from tinytorch.nn.activations import (
    Identity,
    Linear,
    ReLU,
    Sigmoid,
    Softmax,
    TanH,
    Tanh,
)
from tinytorch.tensor import Tensor


def _flatten(data):
    """Flatten nested tensor data for approximate comparisons."""
    if isinstance(data, (list, tuple)):
        return [value for item in data for value in _flatten(item)]

    return [float(data)]


def _assert_tensor_values(tensor, expected):
    """Compare Tensor values against expected nested data."""
    expected_tensor = Tensor(expected)

    assert tensor.shape == expected_tensor.shape
    assert _flatten(tensor.data) == pytest.approx(
        _flatten(expected),
        rel=1e-7,
        abs=1e-9,
    )


def _reference_softmax(values):
    """Independent reference implementation for softmax tests."""
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)

    return [value / total for value in exponentials]


# ReLU


def test_relu_basic_values():
    activation = ReLU()
    x = Tensor([-3.0, -1.0, 0.0, 1.0, 3.0])

    output = activation(x)

    _assert_tensor_values(
        output,
        [0.0, 0.0, 0.0, 1.0, 3.0],
    )


def test_relu_backward():
    x = Tensor([-2.0, 0.0, 3.0], requires_grad=True)

    output = ReLU()(x)
    output.backward(grad=[4.0, 5.0, 6.0])

    _assert_tensor_values(
        Tensor(x.grad),
        [0.0, 0.0, 6.0],
    )


# Sigmoid


def test_sigmoid_basic_values():
    x = Tensor([-1.0, 0.0, 1.0])

    output = Sigmoid()(x)

    expected = [
        1.0 / (1.0 + math.exp(1.0)),
        0.5,
        1.0 / (1.0 + math.exp(-1.0)),
    ]

    _assert_tensor_values(output, expected)


def test_sigmoid_extreme_values_are_stable():
    x = Tensor([-1000.0, 0.0, 1000.0])

    output = Sigmoid()(x)

    _assert_tensor_values(
        output,
        [0.0, 0.5, 1.0],
    )


def test_sigmoid_backward():
    x = Tensor([0.0], requires_grad=True)

    output = Sigmoid()(x)
    output.backward(grad=[2.0])

    # sigmoid'(0) = 0.5 * (1 - 0.5)
    _assert_tensor_values(
        Tensor(x.grad),
        [0.5],
    )


# Tanh


def test_tanh_basic_values():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    output = Tanh()(x)

    expected = [math.tanh(value) for value in [-2.0, -1.0, 0.0, 1.0, 2.0]]

    _assert_tensor_values(output, expected)


def test_tanh_backward():
    x = Tensor([0.0, 1.0], requires_grad=True)

    output = Tanh()(x)
    output.backward(grad=[2.0, 3.0])

    expected = [
        2.0,
        3.0 * (1.0 - math.tanh(1.0) ** 2),
    ]

    _assert_tensor_values(
        Tensor(x.grad),
        expected,
    )


def test_tanh_alias():
    assert TanH is Tanh


# Softmax


def test_softmax_basic_values():
    x = Tensor([1.0, 2.0, 3.0])

    output = Softmax()(x)

    expected = _reference_softmax([1.0, 2.0, 3.0])

    _assert_tensor_values(output, expected)


def test_softmax_probabilities_sum_to_one():
    x = Tensor([2.0, 1.0, 0.5, -1.0])

    output = Softmax()(x)

    assert sum(output.data) == pytest.approx(1.0)


def test_softmax_batched_input():
    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 0.0],
        ]
    )

    output = Softmax()(x)

    expected = [
        _reference_softmax([1.0, 2.0, 3.0]),
        _reference_softmax([2.0, 1.0, 0.0]),
    ]

    _assert_tensor_values(output, expected)

    for row in output.data:
        assert sum(row) == pytest.approx(1.0)


def test_softmax_large_logits_are_stable():
    x = Tensor([1000.0, 1001.0, 1002.0])

    output = Softmax()(x)

    expected = _reference_softmax([1000.0, 1001.0, 1002.0])

    _assert_tensor_values(output, expected)


def test_softmax_backward():
    x = Tensor([0.0, 0.0], requires_grad=True)

    output = Softmax()(x)
    output.backward(grad=[1.0, 0.0])

    # For [0, 0], softmax = [0.5, 0.5].
    # The vector-Jacobian product is [0.25, -0.25].
    _assert_tensor_values(
        Tensor(x.grad),
        [0.25, -0.25],
    )


def test_softmax_rejects_scalar_input():
    x = Tensor(2.0)

    with pytest.raises(ValueError):
        Softmax()(x)


def test_softmax_rejects_empty_final_dimension():
    x = Tensor([])

    with pytest.raises(ValueError):
        Softmax()(x)


# Identity / Linear activation


def test_identity_returns_input_unchanged():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])

    output = Identity()(x)

    assert output is x


def test_linear_activation_is_identity_alias():
    assert Linear is Identity


def test_identity_backward():
    x = Tensor([1.0, 2.0], requires_grad=True)

    output = Identity()(x)
    output.backward(grad=[3.0, 4.0])

    _assert_tensor_values(
        Tensor(x.grad),
        [3.0, 4.0],
    )


# Shared input test across all activation functions

SHARED_INPUT = [
    [-2.0, -1.0, 0.0, 1.0, 2.0],
    [2.0, 1.0, 0.0, -1.0, -2.0],
]


SHARED_EXPECTED = [
    pytest.param(
        ReLU(),
        [
            [0.0, 0.0, 0.0, 1.0, 2.0],
            [2.0, 1.0, 0.0, 0.0, 0.0],
        ],
        id="relu",
    ),
    pytest.param(
        Sigmoid(),
        [
            [
                1.0 / (1.0 + math.exp(2.0)),
                1.0 / (1.0 + math.exp(1.0)),
                0.5,
                1.0 / (1.0 + math.exp(-1.0)),
                1.0 / (1.0 + math.exp(-2.0)),
            ],
            [
                1.0 / (1.0 + math.exp(-2.0)),
                1.0 / (1.0 + math.exp(-1.0)),
                0.5,
                1.0 / (1.0 + math.exp(1.0)),
                1.0 / (1.0 + math.exp(2.0)),
            ],
        ],
        id="sigmoid",
    ),
    pytest.param(
        Tanh(),
        [[math.tanh(v) for v in row] for row in SHARED_INPUT],
        id="tanh",
    ),
    pytest.param(
        Softmax(),
        [_reference_softmax(row) for row in SHARED_INPUT],
        id="softmax",
    ),
    pytest.param(
        Identity(),
        SHARED_INPUT,
        id="identity",
    ),
]


@pytest.mark.parametrize(
    ("activation", "expected"),
    SHARED_EXPECTED,
)
def test_all_activations_on_shared_input(activation, expected):
    """
    Run every activation against the same set of values.

    This helps catch differences in shape handling and
    elementwise versus last-axis behaviour.
    """
    x = Tensor(SHARED_INPUT)

    output = activation(x)

    _assert_tensor_values(output, expected)


# General validations


@pytest.mark.parametrize(
    "activation",
    [
        ReLU(),
        Sigmoid(),
        Tanh(),
        Softmax(),
        Identity(),
    ],
)
def test_activations_reject_non_tensor_input(activation):
    with pytest.raises(TypeError):
        activation([1.0, 2.0, 3.0])
