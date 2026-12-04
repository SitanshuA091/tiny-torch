"""Tests for graph traversal, gradient validation and reverse-mode execution."""

import pytest

from tinytorch.tensor import Tensor
from tinytorch.autograd import (
    accumulate_grad,
    backward,
    topological_sort,
    validate_grad,
    zero_grad,
)


def test_topological_sort_places_parents_before_children():
    """Every parent must appear earlier than its child in the returned ordering."""
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    c = a * b
    d = c + a

    ordered = topological_sort(d)
    positions = {id(node): index for index, node in enumerate(ordered)}

    assert len(ordered) == 4
    for node in ordered:
        for parent in node._prev:
            assert positions[id(parent)] < positions[id(node)]


def test_topological_sort_visits_shared_parent_once():
    """A graph with a reused tensor should contain that tensor only once."""
    a = Tensor(2.0, requires_grad=True)
    output = (a * a) + a
    ordered = topological_sort(output)
    assert len(ordered) == len({id(node) for node in ordered})
    assert sum(node is a for node in ordered) == 1


def test_validate_grad_accepts_matching_scalar_and_array_shapes():
    """Valid upstream gradients should be normalized to floating-point values."""
    scalar = Tensor(2.0, requires_grad=True)
    vector = Tensor([1, 2], requires_grad=True)

    assert validate_grad(scalar, 3) == 3.0
    assert validate_grad(vector, [1, 2]) == [1.0, 2.0]


def test_validate_grad_rejects_shape_mismatch():
    """An upstream gradient with a different shape must fail before graph execution."""
    vector = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(ValueError, match="Gradient shape mismatch"):
        validate_grad(vector, [[1.0, 2.0]])


def test_validate_grad_rejects_ragged_or_non_numeric_values():
    """Gradient validation should reject malformed nested data and non-numeric leaves."""
    matrix = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    with pytest.raises(ValueError, match="Ragged"):
        validate_grad(matrix, [[1.0], [2.0, 3.0]])
    with pytest.raises(TypeError, match="numeric"):
        validate_grad(Tensor(1.0, requires_grad=True), "bad")


def test_backward_requires_gradient_tracking():
    """Calling backward on a tensor outside the gradient graph should raise."""
    output = Tensor(4.0)
    with pytest.raises(RuntimeError, match="requires_grad=False"):
        backward(output)


def test_non_scalar_backward_requires_upstream_gradient():
    """A vector or matrix output needs an explicit upstream gradient seed."""
    output = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(RuntimeError, match="grad is required"):
        backward(output)


def test_backward_scalar_chain_rule():
    """The engine should apply local derivatives in reverse graph order."""
    x = Tensor(3.0, requires_grad=True)
    y = (x * x) + (2.0 * x)

    y.backward()

    assert y.data == 15.0
    assert x.grad == pytest.approx(8.0)


def test_backward_branching_graph_accumulates_all_paths():
    """Contributions arriving through separate graph branches must be summed."""
    x = Tensor(3.0, requires_grad=True)
    y = (x * x) + x

    y.backward()

    assert x.grad == pytest.approx(7.0)


def test_backward_repeated_calls_accumulate_leaf_grad_without_stale_intermediate_grad():
    """Repeated passes should accumulate leaf gradients but recompute intermediate gradients."""
    x = Tensor(3.0, requires_grad=True)
    y = x * x

    y.backward()
    assert x.grad == pytest.approx(6.0)

    y.backward()
    assert x.grad == pytest.approx(12.0)


def test_backward_custom_upstream_gradient():
    """A supplied seed gradient should scale the vector-Jacobian product."""
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = x * x

    y.backward([2.0, 3.0])

    assert x.grad == [8.0, 18.0]


def test_backward_rejects_wrong_upstream_gradient_shape():
    """A malformed seed gradient should be rejected before any gradients are changed."""
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = x * 2.0

    with pytest.raises(ValueError, match="Gradient shape mismatch"):
        y.backward([1.0])
    assert x.grad is None


def test_accumulate_grad_adds_contributions():
    """The accumulation helper should add rather than overwrite an existing gradient."""
    x = Tensor([1.0, 2.0], requires_grad=True)
    accumulate_grad(x, [2.0, 3.0])
    accumulate_grad(x, [4.0, 5.0])
    assert x.grad == [6.0, 8.0]


def test_accumulate_grad_ignores_tensors_not_tracking_gradients():
    """A tensor with requires_grad=False should not retain gradient contributions."""
    x = Tensor(2.0, requires_grad=False)
    accumulate_grad(x, 10.0)
    assert x.grad is None


def test_zero_grad_clears_only_gradient():
    """Resetting gradients must leave tensor data and metadata untouched."""
    x = Tensor([2.0, 3.0], requires_grad=True)
    (x * 2.0).backward([1.0, 1.0])
    zero_grad(x)
    assert x.grad is None
    assert x.data == [2.0, 3.0]
    assert x.requires_grad is True


def test_tensor_backward_and_zero_grad_wrappers_delegate_to_autograd():
    """The public Tensor methods should delegate to the standalone autograd functions."""
    x = Tensor(4.0, requires_grad=True)
    y = x ** 2
    y.backward()
    assert x.grad == pytest.approx(8.0)
    x.zero_grad()
    assert x.grad is None
