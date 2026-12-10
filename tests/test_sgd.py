import pytest

from tinytorch.optim.sgd import SGD
from tinytorch.tensor import Tensor

# --------------------------------------------------
# Basic parameter updates
# --------------------------------------------------


def test_single_step_sgd():
    param = Tensor([1.0, -2.0], requires_grad=True)
    param.grad = [0.5, -1.0]

    optimizer = SGD([param], lr=0.1)
    optimizer.step()

    assert param.data == pytest.approx([0.95, -1.9])


def test_zero_gradient_behavior():
    param = Tensor([1.0, 2.0], requires_grad=True)
    param.grad = [0.0, 0.0]

    optimizer = SGD([param], lr=0.1)
    optimizer.step()

    assert param.data == [1.0, 2.0]


def test_none_gradient_skips_update():
    param = Tensor([1.0, 2.0], requires_grad=True)
    param.grad = None

    optimizer = SGD([param], lr=0.1)
    optimizer.step()

    assert param.data == [1.0, 2.0]


# --------------------------------------------------
# Multi-step convergence
# --------------------------------------------------


def test_multistep_convergence():
    # Minimize f(w) = (w - 3)^2
    param = Tensor(0.0, requires_grad=True)
    optimizer = SGD([param], lr=0.1)

    for _ in range(60):
        optimizer.zero_grad()

        loss = (param - 3.0) ** 2
        loss.backward()

        optimizer.step()

    assert param.data == pytest.approx(3.0, abs=1e-4)


# --------------------------------------------------
# Learning rate
# --------------------------------------------------


def test_zero_learning_rate():
    param = Tensor([2.0], requires_grad=True)
    param.grad = [1.0]

    optimizer = SGD([param], lr=0.0)
    optimizer.step()

    assert param.data == [2.0]


# --------------------------------------------------
# Momentum and dampening
# --------------------------------------------------


def test_momentum():
    param = Tensor([1.0], requires_grad=True)
    optimizer = SGD([param], lr=0.1, momentum=0.9)

    param.grad = [2.0]
    optimizer.step()

    assert param.data == pytest.approx([0.8])

    param.grad = [2.0]
    optimizer.step()

    assert param.data == pytest.approx([0.42])


def test_dampening():
    param = Tensor([1.0], requires_grad=True)

    optimizer = SGD(
        [param],
        lr=0.1,
        momentum=0.9,
        dampening=0.5,
    )

    param.grad = [2.0]
    optimizer.step()

    # First momentum buffer is initialized directly from the gradient.
    assert param.data == pytest.approx([0.8])

    param.grad = [2.0]
    optimizer.step()

    # Second buffer: 0.9 * 2 + (1 - 0.5) * 2 = 2.8
    assert param.data == pytest.approx([0.52])


def test_nesterov():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [2.0]

    optimizer = SGD(
        [param],
        lr=0.1,
        momentum=0.9,
        nesterov=True,
    )

    optimizer.step()

    # Update direction = gradient + momentum * buffer
    assert param.data == pytest.approx([0.62])


# --------------------------------------------------
# Weight decay
# --------------------------------------------------


def test_weight_decay():
    param = Tensor([2.0], requires_grad=True)
    param.grad = [3.0]

    optimizer = SGD(
        [param],
        lr=0.1,
        weight_decay=0.1,
    )

    optimizer.step()

    # Effective gradient = 3 + (0.1 * 2) = 3.2
    assert param.data == pytest.approx([1.68])


# --------------------------------------------------
# Zero gradients
# --------------------------------------------------


def test_zero_grad():
    param = Tensor([1.0, 2.0], requires_grad=True)
    param.grad = [1.0, 2.0]

    optimizer = SGD([param], lr=0.1)
    optimizer.zero_grad()

    assert param.grad == [0.0, 0.0]


def test_zero_grad_set_to_none():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [1.0]

    optimizer = SGD([param])
    optimizer.zero_grad(set_to_none=True)

    assert param.grad is None


def test_zero_grad_preserves_momentum_state():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [1.0]

    optimizer = SGD([param], lr=0.1, momentum=0.9)
    optimizer.step()

    buffer = optimizer.state[id(param)]["momentum_buffer"]

    optimizer.zero_grad()

    assert param.grad == [0.0]
    assert optimizer.state[id(param)]["momentum_buffer"] == buffer


# --------------------------------------------------
# Parameter groups
# --------------------------------------------------


def test_parameter_groups_learning_rates():
    param1 = Tensor([1.0], requires_grad=True)
    param2 = Tensor([1.0], requires_grad=True)

    param1.grad = [1.0]
    param2.grad = [1.0]

    optimizer = SGD(
        [
            {"params": [param1], "lr": 0.1},
            {"params": [param2], "lr": 0.01},
        ],
        lr=0.5,
    )

    optimizer.step()

    assert param1.data == pytest.approx([0.9])
    assert param2.data == pytest.approx([0.99])


# --------------------------------------------------
# Gradient accumulation
# --------------------------------------------------


def test_gradient_accumulation():
    param = Tensor(1.0, requires_grad=True)
    optimizer = SGD([param], lr=0.1)

    # First backward pass contributes gradient 2.
    (param * 2.0).backward()

    # Second backward pass contributes gradient 3.
    (param * 3.0).backward()

    assert param.grad == pytest.approx(5.0)

    optimizer.step()

    # Parameter update: 1 - (0.1 * 5) = 0.5
    assert param.data == pytest.approx(0.5)


# --------------------------------------------------
# Tensor shape validation
# --------------------------------------------------


def test_gradient_shape_mismatch():
    param = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    param.grad = [1.0, 2.0]

    optimizer = SGD([param], lr=0.1)

    with pytest.raises(ValueError):
        optimizer.step()

    # Parameter must not be partially updated.
    assert param.data == [[1.0, 2.0], [3.0, 4.0]]


# --------------------------------------------------
# State isolation
# --------------------------------------------------


def test_state_isolation_between_optimizers():
    param = Tensor([1.0], requires_grad=True)

    optimizer1 = SGD([param], lr=0.1, momentum=0.9)
    optimizer2 = SGD([param], lr=0.1, momentum=0.9)

    param.grad = [1.0]
    optimizer1.step()

    assert id(param) in optimizer1.state
    assert id(param) not in optimizer2.state

    param.grad = [2.0]
    optimizer2.step()

    buffer1 = optimizer1.state[id(param)]["momentum_buffer"]
    buffer2 = optimizer2.state[id(param)]["momentum_buffer"]

    assert buffer1 == [1.0]
    assert buffer2 == [2.0]
    assert buffer1 is not buffer2


# --------------------------------------------------
# Hyperparameter validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"lr": -0.1}, ValueError),
        ({"lr": "0.1"}, TypeError),
        ({"momentum": -0.5}, ValueError),
        ({"weight_decay": -0.1}, ValueError),
        ({"nesterov": True}, ValueError),
        (
            {"momentum": 0.9, "dampening": 0.1, "nesterov": True},
            ValueError,
        ),
    ],
)
def test_invalid_hyperparameters(kwargs, error):
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(error):
        SGD([param], **kwargs)


def test_duplicate_parameters_rejected():
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(ValueError):
        SGD([param, param])
