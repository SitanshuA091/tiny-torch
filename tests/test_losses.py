import math

import pytest

from tinytorch.nn.losses import (
    BCELoss,
    CrossEntropyLoss,
    L1Loss,
    MAELoss,
    MSELoss,
)
from tinytorch.tensor import Tensor


def assert_close(actual, expected, tol=1e-6):
    assert math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)


def assert_nested_close(actual, expected, tol=1e-6):
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_nested_close(a, e, tol)
    else:
        assert_close(actual, expected, tol)


# MSE
def test_mse_basic():
    prediction = Tensor([2.0, 4.0, 6.0], requires_grad=True)
    target = [1.0, 5.0, 4.0]

    loss = MSELoss()(prediction, target)

    assert_close(loss.data, 2.0)


def test_mse_batched():
    prediction = Tensor([[1.0, 2.0], [3.0, 4.0]])
    target = [[1.0, 1.0], [2.0, 4.0]]

    loss = MSELoss()(prediction, target)

    assert_close(loss.data, 0.5)


def test_mse_backward():
    prediction = Tensor([2.0, 4.0], requires_grad=True)

    loss = MSELoss()(prediction, [1.0, 2.0])
    loss.backward()

    assert_nested_close(prediction.grad.data, [1.0, 2.0])


# MAE / L1
def test_mae_basic():
    prediction = Tensor([2.0, 4.0, 6.0])
    target = [1.0, 5.0, 4.0]

    loss = MAELoss()(prediction, target)

    assert_close(loss.data, 4.0 / 3.0)


def test_l1_alias():
    assert L1Loss is MAELoss


def test_mae_backward():
    prediction = Tensor([2.0, 4.0, 6.0], requires_grad=True)

    loss = MAELoss()(prediction, [1.0, 4.0, 4.0])
    loss.backward()

    assert_nested_close(
        prediction.grad.data,
        [1.0 / 3.0, 0.0, 1.0 / 3.0],
    )


# Binary Cross Entropy
def test_bce_basic():
    prediction = Tensor([0.8, 0.3])
    target = [1.0, 0.0]

    loss = BCELoss()(prediction, target)

    expected = (-math.log(0.8) - math.log(0.7)) / 2.0

    assert_close(loss.data, expected)


def test_bce_backward():
    prediction = Tensor([0.8, 0.3], requires_grad=True)

    loss = BCELoss()(prediction, [1.0, 0.0])
    loss.backward()

    expected = [
        (0.8 - 1.0) / (0.8 * 0.2 * 2),
        0.3 / (0.3 * 0.7 * 2),
    ]

    assert_nested_close(prediction.grad.data, expected)


def test_bce_rejects_logits_outside_probability_range():
    prediction = Tensor([2.0, -1.0])

    with pytest.raises(ValueError):
        BCELoss()(prediction, [1.0, 0.0])


# Cross Entropy: integer class targets
def test_cross_entropy_single_sample():
    prediction = Tensor([2.0, 1.0, 0.1], requires_grad=True)

    loss = CrossEntropyLoss()(prediction, 0)

    exp_values = [math.exp(x) for x in [2.0, 1.0, 0.1]]
    expected = -math.log(exp_values[0] / sum(exp_values))

    assert_close(loss.data, expected)


def test_cross_entropy_batch():
    prediction = Tensor(
        [
            [2.0, 1.0, 0.1],
            [0.1, 0.2, 2.0],
        ],
        requires_grad=True,
    )

    loss = CrossEntropyLoss()(prediction, [0, 2])

    first = [2.0, 1.0, 0.1]
    second = [0.1, 0.2, 2.0]

    def sample_loss(logits, target):
        exps = [math.exp(x - max(logits)) for x in logits]
        return -math.log(exps[target] / sum(exps))

    expected = (sample_loss(first, 0) + sample_loss(second, 2)) / 2.0

    assert_close(loss.data, expected)


def test_cross_entropy_backward():
    prediction = Tensor([2.0, 1.0, 0.1], requires_grad=True)

    loss = CrossEntropyLoss()(prediction, 0)
    loss.backward()

    exps = [math.exp(x) for x in [2.0, 1.0, 0.1]]
    total = sum(exps)

    expected = [
        exps[0] / total - 1.0,
        exps[1] / total,
        exps[2] / total,
    ]

    assert_nested_close(prediction.grad.data, expected)


# Cross Entropy: one-hot targets
def test_cross_entropy_one_hot():
    prediction = Tensor([2.0, 1.0, 0.1])

    integer_loss = CrossEntropyLoss()(prediction, 0)
    one_hot_loss = CrossEntropyLoss()(
        prediction,
        [1.0, 0.0, 0.0],
    )

    assert_close(integer_loss.data, one_hot_loss.data)


def test_cross_entropy_batched_one_hot():
    prediction = Tensor(
        [
            [2.0, 1.0, 0.1],
            [0.1, 0.2, 2.0],
        ]
    )

    integer_loss = CrossEntropyLoss()(prediction, [0, 2])

    one_hot_loss = CrossEntropyLoss()(
        prediction,
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )

    assert_close(integer_loss.data, one_hot_loss.data)


# Validation
def test_prediction_must_be_tensor():
    with pytest.raises(TypeError):
        MSELoss()([1.0, 2.0], [1.0, 2.0])


def test_mse_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        MSELoss()(Tensor([1.0, 2.0]), [1.0])


def test_cross_entropy_rejects_invalid_class_index():
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor([1.0, 2.0, 3.0]), 3)


def test_cross_entropy_rejects_invalid_distribution():
    with pytest.raises(ValueError):
        CrossEntropyLoss()(
            Tensor([1.0, 2.0, 3.0]),
            [0.5, 0.5, 0.5],
        )
