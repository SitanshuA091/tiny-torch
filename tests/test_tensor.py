"""Unit tests for Tensor construction, metadata, arithmetic and local gradients."""

import pytest

from tinytorch.tensor import Tensor


def test_scalar_and_nested_tensor_metadata():
    """Scalar and nested inputs should expose consistent shape, rank, size and dtype."""
    scalar = Tensor(3)
    matrix = Tensor([[1, 2.5], [3, 4]])

    assert scalar.shape == ()
    assert scalar.ndim == 0
    assert scalar.size == 1
    assert scalar.dtype is int
    assert matrix.shape == (2, 2)
    assert matrix.ndim == 2
    assert matrix.size == 4
    assert matrix.dtype is float
    assert matrix.data == [[1.0, 2.5], [3.0, 4.0]]


def test_tensor_copy_preserves_dtype_and_values():
    """Constructing a Tensor from another Tensor should copy its data and dtype."""
    original = Tensor([1, 2, 3])
    copied = Tensor(original)
    assert copied.data == original.data
    assert copied.dtype is original.dtype
    assert copied is not original


def test_ragged_input_is_rejected():
    """Nested sequences with inconsistent dimensions must not form a Tensor."""
    with pytest.raises(ValueError, match="Ragged"):
        Tensor([[1, 2], [3]])


def test_unsupported_input_type_is_rejected():
    """Tensor construction should reject values outside the supported numeric types."""
    with pytest.raises(TypeError, match="Unsupported scalar"):
        Tensor("not numeric")


def test_repr_contains_useful_metadata():
    """The representation should expose values, shape, dtype and gradient tracking."""
    value = repr(Tensor([1, 2], requires_grad=True))
    assert "Tensor(data=" in value
    assert "shape=(2,)" in value
    assert "dtype=int" in value
    assert "requires_grad=True" in value


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (lambda a, b: a + b, [4.0, 6.0]),
        (lambda a, b: a - b, [-2.0, -2.0]),
        (lambda a, b: a * b, [3.0, 8.0]),
        (lambda a, b: a / b, [1.0 / 3.0, 0.5]),
    ],
)
def test_elementwise_arithmetic(result, expected):
    """Elementwise arithmetic should return correct values for equal-shaped tensors."""
    a = Tensor([1, 2])
    b = Tensor([3, 4])
    assert result(a, b).data == pytest.approx(expected)


def test_reverse_arithmetic_operators():
    """Python scalar-left arithmetic should dispatch to the Tensor reverse operators."""
    x = Tensor([2.0, 4.0])
    assert (2 + x).data == [4.0, 6.0]
    assert (6 - x).data == [4.0, 2.0]
    assert (3 * x).data == [6.0, 12.0]
    assert (8 / x).data == [4.0, 2.0]


def test_power_and_negation():
    """Power and negation should apply elementwise to every tensor element."""
    x = Tensor([2.0, -3.0])
    assert (x ** 2).data == [4.0, 9.0]
    assert (-x).data == [-2.0, 3.0]


def test_broadcasting_forward_values():
    """A vector and a column vector should broadcast to a two-dimensional result."""
    row = Tensor([1, 2])
    column = Tensor([[10], [20]])
    result = row + column
    assert result.shape == (2, 2)
    assert result.data == [[11.0, 12.0], [21.0, 22.0]]


def test_incompatible_broadcast_shapes_raise():
    """Incompatible dimensions should fail rather than silently reshape operands."""
    with pytest.raises(ValueError, match="Cannot broadcast"):
        _ = Tensor([1, 2]) + Tensor([1, 2, 3])


def test_division_by_zero_raises():
    """Division should explicitly reject zero denominators."""
    with pytest.raises(ZeroDivisionError):
        _ = Tensor([1.0, 2.0]) / Tensor([1.0, 0.0])


def test_matrix_multiplication_forward_values():
    """Two-dimensional matrix multiplication should produce the expected product."""
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])
    assert (a @ b).data == [[19.0, 22.0], [43.0, 50.0]]


def test_matrix_multiplication_rejects_invalid_dimensions():
    """The current implementation intentionally supports only compatible 2D inputs."""
    with pytest.raises(ValueError, match="2D"):
        _ = Tensor([1, 2]) @ Tensor([[1], [2]])
    with pytest.raises(ValueError, match="Inner dimensions"):
        _ = Tensor([[1, 2]]) @ Tensor([[1, 2]])


def test_broadcasting_backward_reduces_gradient_to_original_shapes():
    """Backward broadcasting must sum repeated contributions into each source element."""
    row = Tensor([1.0, 2.0], requires_grad=True)
    column = Tensor([[10.0], [20.0]], requires_grad=True)
    output = row + column

    output.backward([[1.0, 1.0], [1.0, 1.0]])

    assert row.grad == [2.0, 2.0]
    assert column.grad == [[2.0], [2.0]]


def test_matmul_backward_gradients():
    """Matrix multiplication should propagate gradients using the opposite operand transpose."""
    a = Tensor([[1.0, 2.0]], requires_grad=True)
    b = Tensor([[3.0], [4.0]], requires_grad=True)
    output = a @ b

    output.backward([[1.0]])

    assert a.grad == [[3.0, 4.0]]
    assert b.grad == [[1.0], [2.0]]
