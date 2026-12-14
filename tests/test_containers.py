import pytest

from tinytorch.nn.activations import ReLU, Sigmoid, Tanh
from tinytorch.nn.containers import Sequential
from tinytorch.nn.layers import Dropout, Linear
from tinytorch.nn.modules import Module
from tinytorch.tensor import Tensor


class DummyModule(Module):
    """Simple module for testing execution order and mode propagation."""

    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        return x * self.multiplier


class TrackingModule(Module):
    """Module that records whether train/eval mode was propagated."""

    def forward(self, x):
        return x


# Construction and validation


def test_sequential_initialization():
    model = Sequential(
        ReLU(),
        Sigmoid(),
        Tanh(),
    )

    assert len(model) == 3


def test_sequential_empty():
    model = Sequential()
    x = Tensor([1.0, 2.0])

    output = model(x)

    assert output is x
    assert len(model) == 0


def test_sequential_rejects_non_modules():
    with pytest.raises(TypeError):
        Sequential(ReLU(), "invalid")


def test_sequential_append():
    model = Sequential(ReLU())
    model.append(Sigmoid())

    assert len(model) == 2
    assert isinstance(model[1], Sigmoid)


def test_sequential_append_rejects_non_module():
    model = Sequential()

    with pytest.raises(TypeError):
        model.append(123)


# Forward propagation


def test_sequential_forward_order():
    model = Sequential(
        DummyModule(2),
        DummyModule(3),
    )

    x = Tensor([1.0, 2.0])
    output = model(x)

    assert output.data == [6.0, 12.0]


def test_sequential_with_activations():
    model = Sequential(
        ReLU(),
        Sigmoid(),
    )

    x = Tensor([-1.0, 0.0, 1.0])
    output = model(x)

    expected = [
        0.5,
        0.5,
        1.0 / (1.0 + 2.718281828459045**-1),
    ]

    for actual, target in zip(output.data, expected):
        assert actual == pytest.approx(target)


def test_sequential_with_linear_layers():
    model = Sequential(
        Linear(3, 4),
        ReLU(),
        Linear(4, 2),
    )

    x = Tensor([1.0, 2.0, 3.0])
    output = model(x)

    assert output.shape == (2,)


def test_sequential_with_batched_input():
    model = Sequential(
        Linear(3, 4),
        ReLU(),
        Linear(4, 2),
    )

    x = Tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    output = model(x)

    assert output.shape == (2, 2)


# Indexing and iteration
def test_sequential_indexing():
    model = Sequential(
        ReLU(),
        Sigmoid(),
        Tanh(),
    )

    assert isinstance(model[0], ReLU)
    assert isinstance(model[1], Sigmoid)
    assert isinstance(model[-1], Tanh)


def test_sequential_slicing():
    model = Sequential(
        ReLU(),
        Sigmoid(),
        Tanh(),
    )

    result = model[0:2]

    assert isinstance(result, list)
    assert len(result) == 2
    assert isinstance(result[0], ReLU)
    assert isinstance(result[1], Sigmoid)


def test_sequential_iteration():
    modules = [
        ReLU(),
        Sigmoid(),
        Tanh(),
    ]

    model = Sequential(*modules)

    assert list(model) == modules


# Parameter collection


def test_sequential_collects_parameters():
    model = Sequential(
        Linear(3, 4),
        ReLU(),
        Linear(4, 2),
    )

    parameters = model.parameters()

    # Each Linear has a weight and bias.
    assert len(parameters) == 4

    assert all(isinstance(parameter, Tensor) for parameter in parameters)

    assert all(parameter.requires_grad for parameter in parameters)


def test_sequential_parameter_collection_after_append():
    model = Sequential(Linear(3, 4))

    initial_count = len(model.parameters())

    model.append(Linear(4, 2))

    assert len(model.parameters()) == initial_count + 2


def test_sequential_zero_grad():
    model = Sequential(Linear(2, 2))

    parameters = model.parameters()

    for parameter in parameters:
        parameter.grad = Tensor(
            [[1.0] * parameter.shape[-1]]
            if len(parameter.shape) == 2
            else [1.0] * parameter.shape[0]
        )

    model.zero_grad()

    assert all(parameter.grad is None for parameter in parameters)


# Training and evaluation modes


def test_sequential_defaults_to_training_mode():
    model = Sequential(
        Dropout(0.5),
        ReLU(),
    )

    assert model.training is True
    assert all(module.training for module in model)


def test_sequential_eval_propagates_to_children():
    model = Sequential(
        Dropout(0.5),
        ReLU(),
        Dropout(0.2),
    )

    model.eval()

    assert model.training is False
    assert all(not module.training for module in model)


def test_sequential_train_restores_training_mode():
    model = Sequential(
        Dropout(0.5),
        ReLU(),
    )

    model.eval()
    model.train()

    assert model.training is True
    assert all(module.training for module in model)


def test_sequential_train_false():
    model = Sequential(
        Dropout(0.5),
        ReLU(),
    )

    model.train(False)

    assert model.training is False
    assert all(not module.training for module in model)
