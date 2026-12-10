import pytest

from tinytorch.operations import (
    add,
    divide,
    matmul,
    multiply,
    power,
    subtract,
)
from tinytorch.tensor import Tensor

# ---------------------------------------------------------
# Addition
# ---------------------------------------------------------


def test_add_forward():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    result = add(a, b)

    assert result.data == [5.0, 7.0, 9.0]
    assert result.shape == (3,)


def test_add_broadcasting():
    a = Tensor([[1], [2]])
    b = Tensor([[10, 20, 30]])

    result = add(a, b)

    assert result.data == [
        [11.0, 21.0, 31.0],
        [12.0, 22.0, 32.0],
    ]
    assert result.shape == (2, 3)


def test_add_scalar_broadcasting():
    a = Tensor([1, 2, 3])
    result = add(a, 5)

    assert result.data == [6.0, 7.0, 8.0]
    assert result.shape == (3,)


def test_add_gradient():
    a = Tensor([1, 2], requires_grad=True)
    b = Tensor([3, 4], requires_grad=True)

    result = add(a, b)
    result.backward([1.0, 1.0])

    assert a.grad == [1.0, 1.0]
    assert b.grad == [1.0, 1.0]


# ---------------------------------------------------------
# Subtraction
# ---------------------------------------------------------


def test_subtract_forward():
    a = Tensor([5, 8, 10])
    b = Tensor([2, 3, 4])

    result = subtract(a, b)

    assert result.data == [3.0, 5.0, 6.0]
    assert result.shape == (3,)


def test_subtract_broadcasting():
    a = Tensor([[10], [20]])
    b = Tensor([[1, 2, 3]])

    result = subtract(a, b)

    assert result.data == [
        [9.0, 8.0, 7.0],
        [19.0, 18.0, 17.0],
    ]
    assert result.shape == (2, 3)


def test_subtract_gradient():
    a = Tensor([5, 8], requires_grad=True)
    b = Tensor([2, 3], requires_grad=True)

    result = subtract(a, b)
    result.backward([1.0, 1.0])

    assert a.grad == [1.0, 1.0]
    assert b.grad == [-1.0, -1.0]


# ---------------------------------------------------------
# Multiplication
# ---------------------------------------------------------


def test_multiply_forward():
    a = Tensor([2, 3, 4])
    b = Tensor([5, 6, 7])

    result = multiply(a, b)

    assert result.data == [10.0, 18.0, 28.0]
    assert result.shape == (3,)


def test_multiply_broadcasting():
    a = Tensor([[2], [3]])
    b = Tensor([[4, 5, 6]])

    result = multiply(a, b)

    assert result.data == [
        [8.0, 10.0, 12.0],
        [12.0, 15.0, 18.0],
    ]
    assert result.shape == (2, 3)


def test_multiply_gradient():
    a = Tensor([2, 3], requires_grad=True)
    b = Tensor([4, 5], requires_grad=True)

    result = multiply(a, b)
    result.backward([1.0, 1.0])

    assert a.grad == [4.0, 5.0]
    assert b.grad == [2.0, 3.0]


def test_multiply_broadcast_gradient():
    a = Tensor([[2], [3]], requires_grad=True)
    b = Tensor([[4, 5, 6]], requires_grad=True)

    result = multiply(a, b)
    result.backward(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )

    assert a.grad == [[15.0], [15.0]]
    assert b.grad == [[5.0, 5.0, 5.0]]


# ---------------------------------------------------------
# Division
# ---------------------------------------------------------


def test_divide_forward():
    a = Tensor([6, 8, 10])
    b = Tensor([2, 4, 5])

    result = divide(a, b)

    assert result.data == [3.0, 2.0, 2.0]
    assert result.shape == (3,)


def test_divide_by_zero():
    a = Tensor([1, 2])
    b = Tensor([1, 0])

    with pytest.raises(ZeroDivisionError):
        divide(a, b)


def test_divide_gradient():
    a = Tensor([6, 8], requires_grad=True)
    b = Tensor([2, 4], requires_grad=True)

    result = divide(a, b)
    result.backward([1.0, 1.0])

    assert a.grad == [0.5, 0.25]
    assert b.grad == [-1.5, -0.5]


def test_divide_broadcasting():
    a = Tensor([[10], [20]])
    b = Tensor([[2, 5]])

    result = divide(a, b)

    assert result.data == [
        [5.0, 2.0],
        [10.0, 4.0],
    ]
    assert result.shape == (2, 2)


# ---------------------------------------------------------
# Matrix multiplication
# ---------------------------------------------------------


def test_matmul_forward():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])

    result = matmul(a, b)

    assert result.data == [
        [19.0, 22.0],
        [43.0, 50.0],
    ]
    assert result.shape == (2, 2)


def test_matmul_non_square():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    b = Tensor([[1, 2], [3, 4], [5, 6]])

    result = matmul(a, b)

    assert result.data == [
        [22.0, 28.0],
        [49.0, 64.0],
    ]
    assert result.shape == (2, 2)


def test_matmul_gradient():
    a = Tensor([[1, 2], [3, 4]], requires_grad=True)
    b = Tensor([[5, 6], [7, 8]], requires_grad=True)

    result = matmul(a, b)
    result.backward(
        [
            [1.0, 1.0],
            [1.0, 1.0],
        ]
    )

    assert a.grad == [
        [11.0, 15.0],
        [11.0, 15.0],
    ]

    assert b.grad == [
        [4.0, 4.0],
        [6.0, 6.0],
    ]


def test_matmul_invalid_dimensions():
    a = Tensor([1, 2, 3])
    b = Tensor([[1], [2], [3]])

    with pytest.raises(ValueError):
        matmul(a, b)


def test_matmul_incompatible_shapes():
    a = Tensor([[1, 2]])
    b = Tensor([[1, 2]])

    with pytest.raises(ValueError):
        matmul(a, b)


# ---------------------------------------------------------
# Power
# ---------------------------------------------------------


def test_power_forward():
    a = Tensor([2, 3, 4])

    result = power(a, 2)

    assert result.data == [4.0, 9.0, 16.0]
    assert result.shape == (3,)


def test_power_fractional_exponent():
    a = Tensor([4, 9, 16])

    result = power(a, 0.5)

    assert result.data == [2.0, 3.0, 4.0]


def test_power_gradient():
    a = Tensor([2, 3], requires_grad=True)

    result = power(a, 3)
    result.backward([1.0, 1.0])

    assert a.grad == [12.0, 27.0]


def test_power_invalid_exponent():
    a = Tensor([2, 3])

    with pytest.raises(TypeError):
        power(a, "2")


# ---------------------------------------------------------
# Shape compatibility and requires_grad
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "operation",
    [add, subtract, multiply, divide],
)
def test_incompatible_broadcast_shapes(operation):
    a = Tensor([[1, 2, 3]])
    b = Tensor([[1, 2]])

    with pytest.raises(ValueError):
        operation(a, b)


def test_operation_requires_grad_propagation():
    a = Tensor([1, 2], requires_grad=True)
    b = Tensor([3, 4], requires_grad=False)

    assert add(a, b).requires_grad
    assert subtract(a, b).requires_grad
    assert multiply(a, b).requires_grad
    assert divide(a, b).requires_grad
    assert power(a, 2).requires_grad


def test_no_grad_inputs():
    a = Tensor([1, 2], requires_grad=False)
    b = Tensor([3, 4], requires_grad=False)

    result = multiply(a, b)

    assert not result.requires_grad
    assert result.grad is None


def test_scalar_power_gradient():
    a = Tensor(3.0, requires_grad=True)

    result = power(a, 2)
    result.backward()

    assert a.grad == 6.0
