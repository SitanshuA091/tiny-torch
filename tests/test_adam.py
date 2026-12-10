import math

import pytest

from tinytorch.optim.adam import Adam
from tinytorch.tensor import Tensor

# --------------------------------------------------
# Basic parameter updates and bias correction
# --------------------------------------------------


def test_single_step_adam():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [2.0]

    optimizer = Adam(
        [param],
        lr=0.1,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    optimizer.step()

    # Bias correction makes the first-step update approximately 0.1.
    assert param.data == pytest.approx([0.9], abs=1e-7)


def test_bias_correction_first_step():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [2.0]

    optimizer = Adam([param], lr=0.1)
    optimizer.step()

    state = optimizer.state[id(param)]

    assert state["step"] == 1
    assert state["exp_avg"] == pytest.approx([0.2])
    assert state["exp_avg_sq"] == pytest.approx([0.004])


def test_bias_correction_multiple_steps():
    param = Tensor([1.0], requires_grad=True)

    optimizer = Adam(
        [param],
        lr=0.01,
        betas=(0.5, 0.25),
    )

    param.grad = [2.0]
    optimizer.step()

    assert optimizer.state[id(param)]["step"] == 1
    assert optimizer.state[id(param)]["exp_avg"] == pytest.approx([1.0])
    assert optimizer.state[id(param)]["exp_avg_sq"] == pytest.approx([3.0])

    param.grad = [4.0]
    optimizer.step()

    state = optimizer.state[id(param)]

    assert state["step"] == 2
    assert state["exp_avg"] == pytest.approx([2.5])
    assert state["exp_avg_sq"] == pytest.approx([12.75])


# --------------------------------------------------
# First and second moment buffers
# --------------------------------------------------


def test_moment_buffers_are_independent_per_parameter():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([1.0], requires_grad=True)

    p1.grad = [1.0]
    p2.grad = [3.0]

    optimizer = Adam([p1, p2])
    optimizer.step()

    state1 = optimizer.state[id(p1)]
    state2 = optimizer.state[id(p2)]

    assert state1["exp_avg"] == pytest.approx([0.1])
    assert state2["exp_avg"] == pytest.approx([0.3])

    assert state1["exp_avg_sq"] == pytest.approx([0.001])
    assert state2["exp_avg_sq"] == pytest.approx([0.009])


def test_moment_buffers_are_separate_objects():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([1.0], requires_grad=True)

    p1.grad = [1.0]
    p2.grad = [1.0]

    optimizer = Adam([p1, p2])
    optimizer.step()

    state1 = optimizer.state[id(p1)]
    state2 = optimizer.state[id(p2)]

    assert state1["exp_avg"] is not state2["exp_avg"]
    assert state1["exp_avg_sq"] is not state2["exp_avg_sq"]


# --------------------------------------------------
# Beta hyperparameters
# --------------------------------------------------


@pytest.mark.parametrize(
    "betas",
    [
        (0.0, 0.0),
        (0.0, 0.999),
        (0.9, 0.0),
        (0.9, 0.999),
    ],
)
def test_valid_beta_boundaries(betas):
    param = Tensor([1.0], requires_grad=True)
    optimizer = Adam([param], betas=betas)

    assert optimizer.param_groups[0]["betas"] == betas


@pytest.mark.parametrize(
    "betas",
    [
        (1.0, 0.9),
        (0.9, 1.0),
        (-0.1, 0.9),
        (0.9, -0.1),
        (1.1, 0.9),
        (0.9, float("nan")),
        (0.9,),
    ],
)
def test_invalid_betas(betas):
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(ValueError):
        Adam([param], betas=betas)


@pytest.mark.parametrize(
    "betas",
    [
        "invalid",
        (0.9, "invalid"),
        (True, 0.9),
    ],
)
def test_invalid_beta_types(betas):
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(TypeError):
        Adam([param], betas=betas)


def test_zero_betas():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [5.0]

    optimizer = Adam(
        [param],
        lr=0.1,
        betas=(0.0, 0.0),
    )

    optimizer.step()

    # With beta1=beta2=0, first and second moments
    # use only the current gradient.
    assert param.data == pytest.approx([0.9])


# --------------------------------------------------
# Epsilon and numerical stability
# --------------------------------------------------


def test_epsilon_prevents_division_by_zero():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [0.0]

    optimizer = Adam([param], eps=1e-8)
    optimizer.step()

    assert param.data == [1.0]
    assert math.isfinite(param.data[0])


def test_small_gradients_remain_finite():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [1e-20]

    optimizer = Adam([param], eps=1e-8)
    optimizer.step()

    assert math.isfinite(param.data[0])


def test_invalid_epsilon():
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(ValueError):
        Adam([param], eps=0.0)

    with pytest.raises(ValueError):
        Adam([param], eps=-1e-8)

    with pytest.raises(TypeError):
        Adam([param], eps="1e-8")


# --------------------------------------------------
# Adaptive learning rate behaviour
# --------------------------------------------------


def test_adaptive_scaling_across_gradient_magnitudes():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([1.0], requires_grad=True)

    p1.grad = [1.0]
    p2.grad = [1000.0]

    optimizer = Adam(
        [p1, p2],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-12,
    )

    optimizer.step()

    # Adam normalizes the first-step gradient by its magnitude.
    # Both positive gradients produce approximately equal updates.
    update1 = 1.0 - p1.data[0]
    update2 = 1.0 - p2.data[0]

    assert update1 == pytest.approx(0.1, abs=1e-10)
    assert update2 == pytest.approx(0.1, abs=1e-10)
    assert update1 == pytest.approx(update2, abs=1e-10)


def test_adaptive_scaling_per_coordinate():
    param = Tensor([1.0, 1.0], requires_grad=True)
    param.grad = [1.0, 100.0]

    optimizer = Adam(
        [param],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-12,
    )

    optimizer.step()

    assert param.data[0] == pytest.approx(0.9, abs=1e-10)
    assert param.data[1] == pytest.approx(0.9, abs=1e-10)


# --------------------------------------------------
# Weight decay: L2 vs AdamW
# --------------------------------------------------


def test_l2_weight_decay():
    param = Tensor([2.0], requires_grad=True)
    param.grad = [0.0]

    optimizer = Adam(
        [param],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-12,
        weight_decay=0.1,
    )

    optimizer.step()

    # Effective gradient = 0 + (0.1 * 2) = 0.2.
    # Adam's normalized update is approximately 0.1.
    assert param.data == pytest.approx([1.9], abs=1e-9)


def test_decoupled_weight_decay():
    param = Tensor([2.0], requires_grad=True)
    param.grad = [0.0]

    optimizer = Adam(
        [param],
        lr=0.1,
        weight_decay=0.1,
        decoupled_weight_decay=True,
    )

    optimizer.step()

    # AdamW: 2 * (1 - 0.1 * 0.1) = 1.98.
    assert param.data == pytest.approx([1.98])


def test_no_weight_decay_by_default():
    param = Tensor([2.0], requires_grad=True)
    param.grad = [0.0]

    optimizer = Adam([param])
    optimizer.step()

    assert param.data == [2.0]


# --------------------------------------------------
# Learning rate
# --------------------------------------------------


def test_zero_learning_rate():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [2.0]

    optimizer = Adam([param], lr=0.0)
    optimizer.step()

    assert param.data == [1.0]

    # Moments still update even when learning rate is zero.
    assert optimizer.state[id(param)]["step"] == 1


# --------------------------------------------------
# Zero gradients and missing gradients
# --------------------------------------------------


def test_zero_gradient_behavior():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [0.0]

    optimizer = Adam([param])
    optimizer.step()

    assert param.data == [1.0]


def test_none_gradient_skips_update_and_state():
    param = Tensor([1.0], requires_grad=True)
    param.grad = None

    optimizer = Adam([param])
    optimizer.step()

    assert param.data == [1.0]
    assert id(param) not in optimizer.state


def test_zero_grad():
    param = Tensor([1.0, 2.0], requires_grad=True)
    param.grad = [1.0, 2.0]

    optimizer = Adam([param])
    optimizer.zero_grad()

    assert param.grad == [0.0, 0.0]


def test_zero_grad_set_to_none():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [1.0]

    optimizer = Adam([param])
    optimizer.zero_grad(set_to_none=True)

    assert param.grad is None


def test_zero_grad_preserves_moment_state():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [1.0]

    optimizer = Adam([param])
    optimizer.step()

    state_before = {
        "step": optimizer.state[id(param)]["step"],
        "exp_avg": optimizer.state[id(param)]["exp_avg"].copy(),
        "exp_avg_sq": optimizer.state[id(param)]["exp_avg_sq"].copy(),
    }

    optimizer.zero_grad()

    state_after = optimizer.state[id(param)]

    assert state_after["step"] == state_before["step"]
    assert state_after["exp_avg"] == state_before["exp_avg"]
    assert state_after["exp_avg_sq"] == state_before["exp_avg_sq"]


# --------------------------------------------------
# Parameter groups
# --------------------------------------------------


def test_parameter_groups_learning_rates():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([1.0], requires_grad=True)

    p1.grad = [1.0]
    p2.grad = [1.0]

    optimizer = Adam(
        [
            {"params": [p1], "lr": 0.1},
            {"params": [p2], "lr": 0.01},
        ],
        lr=0.5,
        betas=(0.0, 0.0),
    )

    optimizer.step()

    assert p1.data == pytest.approx([0.9])
    assert p2.data == pytest.approx([0.99])


def test_parameter_group_beta_override():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([1.0], requires_grad=True)

    p1.grad = [1.0]
    p2.grad = [1.0]

    optimizer = Adam(
        [
            {"params": [p1], "betas": (0.0, 0.0)},
            {"params": [p2], "betas": (0.9, 0.999)},
        ]
    )

    optimizer.step()

    assert optimizer.state[id(p1)]["exp_avg"] == pytest.approx([1.0])
    assert optimizer.state[id(p2)]["exp_avg"] == pytest.approx([0.1])


def test_duplicate_parameters_rejected():
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(ValueError):
        Adam([param, param])


def test_empty_parameter_group_rejected():
    with pytest.raises(ValueError):
        Adam([])

    with pytest.raises(ValueError):
        Adam([{"params": []}])


# --------------------------------------------------
# Gradient accumulation
# --------------------------------------------------


def test_gradient_accumulation():
    param = Tensor(1.0, requires_grad=True)
    optimizer = Adam([param], lr=0.1)

    (param * 2.0).backward()
    (param * 3.0).backward()

    assert param.grad == pytest.approx(5.0)

    optimizer.step()

    assert optimizer.state[id(param)]["step"] == 1
    assert optimizer.state[id(param)]["exp_avg"] == pytest.approx(0.5)


def test_step_does_not_automatically_clear_gradients():
    param = Tensor([1.0], requires_grad=True)
    param.grad = [2.0]

    optimizer = Adam([param])
    optimizer.step()

    assert param.grad == [2.0]


# --------------------------------------------------
# Tensor shapes
# --------------------------------------------------


def test_scalar_tensor():
    param = Tensor(1.0, requires_grad=True)
    param.grad = 2.0

    optimizer = Adam([param])
    optimizer.step()

    assert param.data == pytest.approx(0.999)


def test_matrix_tensor():
    param = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True,
    )

    param.grad = [
        [1.0, 1.0],
        [1.0, 1.0],
    ]

    optimizer = Adam([param], lr=0.1)
    optimizer.step()

    assert param.data == pytest.approx(
        [
            [0.9, 1.9],
            [2.9, 3.9],
        ]
    )


def test_gradient_shape_mismatch():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

    p1.grad = [1.0]
    p2.grad = [1.0, 2.0]

    optimizer = Adam([p1, p2])

    with pytest.raises(ValueError):
        optimizer.step()

    # Validation happens before any parameter update or state creation.
    assert p1.data == [1.0]
    assert p2.data == [[1.0, 2.0], [3.0, 4.0]]
    assert optimizer.state == {}


# --------------------------------------------------
# Optimizer state isolation
# --------------------------------------------------


def test_state_isolation_between_optimizers():
    param = Tensor([1.0], requires_grad=True)

    optimizer1 = Adam([param])
    optimizer2 = Adam([param])

    param.grad = [1.0]
    optimizer1.step()

    param.grad = [2.0]
    optimizer2.step()

    state1 = optimizer1.state[id(param)]
    state2 = optimizer2.state[id(param)]

    assert state1["step"] == 1
    assert state2["step"] == 1

    assert state1["exp_avg"] == pytest.approx([0.1])
    assert state2["exp_avg"] == pytest.approx([0.2])

    assert state1["exp_avg"] is not state2["exp_avg"]


def test_state_is_independent_per_parameter_step():
    p1 = Tensor([1.0], requires_grad=True)
    p2 = Tensor([1.0], requires_grad=True)

    optimizer = Adam([p1, p2])

    p1.grad = [1.0]
    p2.grad = [2.0]

    optimizer.step()

    p1.grad = [1.0]
    p2.grad = None

    optimizer.step()

    assert optimizer.state[id(p1)]["step"] == 2
    assert optimizer.state[id(p2)]["step"] == 1


# --------------------------------------------------
# Hyperparameter validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"lr": -0.1}, ValueError),
        ({"lr": "0.1"}, TypeError),
        ({"weight_decay": -0.1}, ValueError),
        ({"weight_decay": "0.1"}, TypeError),
        ({"eps": -1.0}, ValueError),
        ({"decoupled_weight_decay": 1}, TypeError),
    ],
)
def test_invalid_hyperparameters(kwargs, error):
    param = Tensor([1.0], requires_grad=True)

    with pytest.raises(error):
        Adam([param], **kwargs)
