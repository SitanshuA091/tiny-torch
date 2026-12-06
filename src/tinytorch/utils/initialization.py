import random

from tinytorch.tensor import Tensor


def _validate_shape(shape):
    if isinstance(shape, int):
        shape = (shape,)

    if not isinstance(shape, (tuple, list)):
        raise TypeError("Shape must be an integer, tuple, or list.")

    if not shape:
        raise ValueError("Shape cannot be empty.")

    if any(not isinstance(dim, int) or isinstance(dim, bool) for dim in shape):
        raise TypeError("All dimensions must be integers.")

    if any(dim <= 0 for dim in shape):
        raise ValueError("All dimensions must be positive.")

    return tuple(shape)


def _fill(shape, value):
    if len(shape) == 1:
        return [value] * shape[0]

    return [_fill(shape[1:], value) for _ in range(shape[0])]


def zeros(shape, requires_grad=False):
    shape = _validate_shape(shape)
    return Tensor(_fill(shape, 0.0), requires_grad=requires_grad)


def ones(shape, requires_grad=False):
    shape = _validate_shape(shape)
    return Tensor(_fill(shape, 1.0), requires_grad=requires_grad)


def rand(shape, requires_grad=False):
    shape = _validate_shape(shape)

    def generate(current_shape):
        if len(current_shape) == 1:
            return [random.random() for _ in range(current_shape[0])]

        return [generate(current_shape[1:]) for _ in range(current_shape[0])]

    return Tensor(generate(shape), requires_grad=requires_grad)