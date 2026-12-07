import pytest
import math

from tinytorch.utils.initialization import zeros, ones, rand, xavier_normal, xavier_uniform, kaiming_normal, kaiming_uniform


def test_zeros():
    tensor = zeros((2, 3))

    assert tensor.shape == (2, 3)
    assert tensor.data == [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]


def test_ones():
    tensor = ones((2, 2))

    assert tensor.shape == (2, 2)
    assert tensor.data == [
        [1.0, 1.0],
        [1.0, 1.0],
    ]


def test_rand():
    tensor = rand((2, 3))

    assert tensor.shape == (2, 3)
    assert all(
        0.0 <= value < 1.0
        for row in tensor.data
        for value in row
    )


def test_integer_shape():
    tensor = zeros(4)

    assert tensor.shape == (4,)
    assert tensor.data == [0.0] * 4


def test_requires_grad():
    tensor = ones((2, 2), requires_grad=True)

    assert tensor.requires_grad is True


@pytest.mark.parametrize("shape", [(), (0, 3), (-1, 2)])
def test_invalid_shapes(shape):
    with pytest.raises(ValueError):
        zeros(shape)


@pytest.mark.parametrize("shape", ["2,3", (2, 2.5), (True, 3)])
def test_invalid_shape_types(shape):
    with pytest.raises(TypeError):
        ones(shape)
        
# xavier and kaiming dedicated tests(GPT)


def flatten(data):
    if isinstance(data, list):
        return [value for item in data for value in flatten(item)]
    return [data]


def mean(values):
    return sum(values) / len(values)


def variance(values):
    avg = mean(values)
    return sum((x - avg) ** 2 for x in values) / len(values)


def test_xavier_normal():
    tensor = xavier_normal((100, 100))

    values = flatten(tensor.data)
    expected_var = 2 / (100 + 100)

    assert tensor.shape == (100, 100)
    assert abs(mean(values)) < 0.02
    assert abs(variance(values) - expected_var) < 0.002


def test_xavier_uniform():
    tensor = xavier_uniform((100, 100))

    values = flatten(tensor.data)
    limit = math.sqrt(6 / (100 + 100))
    expected_var = 2 / (100 + 100)

    assert tensor.shape == (100, 100)
    assert all(-limit <= x <= limit for x in values)
    assert abs(mean(values)) < 0.02
    assert abs(variance(values) - expected_var) < 0.002


def test_kaiming_normal():
    tensor = kaiming_normal((100, 100))

    values = flatten(tensor.data)
    expected_var = 2 / 100

    assert tensor.shape == (100, 100)
    assert abs(mean(values)) < 0.03
    assert abs(variance(values) - expected_var) < 0.004


def test_kaiming_uniform():
    tensor = kaiming_uniform((100, 100))

    values = flatten(tensor.data)
    limit = math.sqrt(6 / 100)
    expected_var = 2 / 100

    assert tensor.shape == (100, 100)
    assert all(-limit <= x <= limit for x in values)
    assert abs(mean(values)) < 0.03
    assert abs(variance(values) - expected_var) < 0.004


def test_initialization_requires_grad():
    initializers = [
        xavier_normal,
        xavier_uniform,
        kaiming_normal,
        kaiming_uniform,
    ]

    for initializer in initializers:
        tensor = initializer((4, 4), requires_grad=True)
        assert tensor.requires_grad is True


@pytest.mark.parametrize(
    "initializer",
    [
        xavier_normal,
        xavier_uniform,
        kaiming_normal,
        kaiming_uniform,
    ],
)
@pytest.mark.parametrize("shape", [(4,), ()])
def test_initialization_requires_at_least_2d(initializer, shape):
    with pytest.raises(ValueError):
        initializer(shape)