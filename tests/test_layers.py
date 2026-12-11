import random

import pytest

from tinytorch.autograd import backward
from tinytorch.nn.layers import Dropout, Flatten, Linear
from tinytorch.tensor import Tensor

# Linear tests


def test_linear_initialization():
    layer = Linear(3, 2)

    assert layer.weight.shape == (3, 2)
    assert layer.bias.shape == (2,)
    assert layer.weight.requires_grad
    assert layer.bias.requires_grad


def test_linear_without_bias():
    layer = Linear(3, 2, bias=False)

    assert layer.weight.shape == (3, 2)
    assert layer.bias is None


def test_linear_forward_1d():
    layer = Linear(2, 2)

    layer.weight.data = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    layer.bias.data = [0.5, 1.0]

    x = Tensor([2.0, 3.0])
    output = layer(x)

    assert output.shape == (2,)
    assert output.data == [11.5, 17.0]


def test_linear_forward_2d():
    layer = Linear(2, 2)

    layer.weight.data = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    layer.bias.data = [0.0, 0.0]

    x = Tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    output = layer(x)

    assert output.shape == (2, 2)
    assert output.data == [
        [7.0, 10.0],
        [15.0, 22.0],
    ]


def test_linear_invalid_input_type():
    layer = Linear(3, 2)

    with pytest.raises(TypeError):
        layer([1.0, 2.0, 3.0])


def test_linear_invalid_feature_dimension():
    layer = Linear(3, 2)
    x = Tensor([1.0, 2.0])

    with pytest.raises(ValueError):
        layer(x)


def test_linear_invalid_input_dimensions():
    layer = Linear(3, 2)
    x = Tensor([[[1.0, 2.0, 3.0]]])

    with pytest.raises(ValueError):
        layer(x)


def test_linear_invalid_initialization():
    with pytest.raises(TypeError):
        Linear(2.5, 3)

    with pytest.raises(ValueError):
        Linear(0, 3)

    with pytest.raises(TypeError):
        Linear(3, 2, bias=1)


def test_linear_parameter_collection():
    layer = Linear(3, 2)

    params = layer.parameters()

    assert len(params) == 2
    assert layer.weight in params
    assert layer.bias in params


def test_linear_backward():
    layer = Linear(2, 2, bias=False)

    layer.weight.data = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]

    x = Tensor([2.0, 3.0], requires_grad=True)
    output = layer(x)

    backward(output, grad=[1.0, 1.0])

    assert x.grad == [3.0, 7.0]
    assert layer.weight.grad == [
        [2.0, 2.0],
        [3.0, 3.0],
    ]


# Flatten tests


def test_flatten_preserves_batch_dimension():
    layer = Flatten()

    x = Tensor(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        ]
    )

    output = layer(x)

    assert output.shape == (2, 4)
    assert output.data == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]


def test_flatten_all_dimensions():
    layer = Flatten(start_dim=0)

    x = Tensor(
        [
            [1, 2],
            [3, 4],
        ]
    )

    output = layer(x)

    assert output.shape == (4,)
    assert output.data == [1, 2, 3, 4]


def test_flatten_start_dim():
    layer = Flatten(start_dim=2)

    x = Tensor(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        ]
    )

    output = layer(x)

    assert output.shape == (2, 2, 2)
    assert output.data == x.data


def test_flatten_returns_input_when_no_dimensions_to_flatten():
    layer = Flatten(start_dim=2)
    x = Tensor([1, 2])

    assert layer(x) is x


def test_flatten_invalid_input():
    layer = Flatten()

    with pytest.raises(TypeError):
        layer([1, 2, 3])


def test_flatten_invalid_start_dim():
    with pytest.raises(TypeError):
        Flatten(start_dim=1.5)

    with pytest.raises(ValueError):
        Flatten(start_dim=-1)


def test_flatten_backward():
    layer = Flatten()

    x = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True,
    )

    output = layer(x)

    backward(output, grad=[1.0, 2.0, 3.0, 4.0])

    assert x.grad == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]


# Dropout tests


def test_dropout_evaluation_mode():
    layer = Dropout(p=0.5)
    layer.eval()

    x = Tensor([1.0, 2.0, 3.0])
    output = layer(x)

    assert output is x


def test_dropout_zero_probability():
    layer = Dropout(p=0)

    x = Tensor([1.0, 2.0, 3.0])
    output = layer(x)

    assert output is x


def test_dropout_training_mode():
    random.seed(42)

    layer = Dropout(p=0.5)
    x = Tensor([1.0, 2.0, 3.0])

    output = layer(x)

    assert output.shape == x.shape
    assert all(
        value in (0.0, 2.0 * original) for value, original in zip(output.data, x.data)
    )


def test_dropout_backward():
    random.seed(42)

    layer = Dropout(p=0.5)
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    output = layer(x)

    backward(output, grad=[1.0, 1.0, 1.0])

    assert x.grad is not None
    assert all(value in (0.0, 2.0) for value in x.grad)


def test_dropout_invalid_probability():
    with pytest.raises(ValueError):
        Dropout(-0.1)

    with pytest.raises(ValueError):
        Dropout(1.0)

    with pytest.raises(TypeError):
        Dropout("0.5")

    with pytest.raises(TypeError):
        Dropout(True)


def test_dropout_invalid_input():
    layer = Dropout()

    with pytest.raises(TypeError):
        layer([1.0, 2.0])
