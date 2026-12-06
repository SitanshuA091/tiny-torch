import pytest

from tinytorch.utils.initialization import zeros, ones, rand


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