
import math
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


def _generate(shape, generator):
    if len(shape) == 1:
        return [generator() for _ in range(shape[0])]

    return [_generate(shape[1:], generator) for _ in range(shape[0])]


def _fan_in_out(shape):
    if len(shape) < 2:
        raise ValueError("Initialization requires at least 2 dimensions.")

    fan_in = shape[-2]
    fan_out = shape[-1]

    return fan_in, fan_out


def zeros(shape, requires_grad=False):
    shape = _validate_shape(shape)
    return Tensor(_fill(shape, 0.0), requires_grad=requires_grad)


def ones(shape, requires_grad=False):
    shape = _validate_shape(shape)
    return Tensor(_fill(shape, 1.0), requires_grad=requires_grad)


def rand(shape, requires_grad=False):
    shape = _validate_shape(shape)
    data = _generate(shape, random.random)
    return Tensor(data, requires_grad=requires_grad)


def xavier_normal(shape, requires_grad=False):
    shape = _validate_shape(shape)
    fan_in, fan_out = _fan_in_out(shape)

    std = math.sqrt(2.0 / (fan_in + fan_out))

    data = _generate(
        shape,
        lambda: random.gauss(0.0, std)
    )

    return Tensor(data, requires_grad=requires_grad)


def xavier_uniform(shape, requires_grad=False):
    shape = _validate_shape(shape)
    fan_in, fan_out = _fan_in_out(shape)

    limit = math.sqrt(6.0 / (fan_in + fan_out))

    data = _generate(
        shape,
        lambda: random.uniform(-limit, limit)
    )

    return Tensor(data, requires_grad=requires_grad)


def kaiming_normal(shape, requires_grad=False):
    shape = _validate_shape(shape)
    fan_in, _ = _fan_in_out(shape)

    std = math.sqrt(2.0 / fan_in)

    data = _generate(
        shape,
        lambda: random.gauss(0.0, std)
    )

    return Tensor(data, requires_grad=requires_grad)


def kaiming_uniform(shape, requires_grad=False):
    shape = _validate_shape(shape)
    fan_in, _ = _fan_in_out(shape)

    limit = math.sqrt(6.0 / fan_in)

    data = _generate(
        shape,
        lambda: random.uniform(-limit, limit)
    )

    return Tensor(data, requires_grad=requires_grad)
