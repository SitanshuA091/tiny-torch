from tinytorch.tensor import Tensor, _binary_op, _matmul_2d, _unary_op, _unbroadcast


def add(a: Tensor, b) -> Tensor:
    """Element-wise addition with broadcasting and gradient propagation."""
    b = Tensor._as_tensor(a, b)

    out_data, out_shape = _binary_op(
        a.data,
        a.shape,
        b.data,
        b.shape,
        lambda x, y: float(x) + float(y),
    )

    out = Tensor(
        out_data,
        requires_grad=a.requires_grad or b.requires_grad,
        dtype=float,
        _children=(a, b),
        _op="+",
    )

    def _backward():
        if out.grad is None:
            return

        if a.requires_grad:
            a._add_grad(_unbroadcast(out.grad, out_shape, a.shape))

        if b.requires_grad:
            b._add_grad(_unbroadcast(out.grad, out_shape, b.shape))

    out._backward = _backward
    return out


def subtract(a: Tensor, b) -> Tensor:
    """Element-wise subtraction with broadcasting and gradient propagation."""
    b = Tensor._as_tensor(a, b)

    out_data, out_shape = _binary_op(
        a.data,
        a.shape,
        b.data,
        b.shape,
        lambda x, y: float(x) - float(y),
    )

    out = Tensor(
        out_data,
        requires_grad=a.requires_grad or b.requires_grad,
        dtype=float,
        _children=(a, b),
        _op="-",
    )

    def _backward():
        if out.grad is None:
            return

        if a.requires_grad:
            a._add_grad(_unbroadcast(out.grad, out_shape, a.shape))

        if b.requires_grad:
            neg_grad = _unary_op(out.grad, out_shape, lambda g: -float(g))
            b._add_grad(_unbroadcast(neg_grad, out_shape, b.shape))

    out._backward = _backward
    return out


def multiply(a: Tensor, b) -> Tensor:
    """Element-wise multiplication with broadcasting and gradient propagation."""
    b = Tensor._as_tensor(a, b)

    out_data, out_shape = _binary_op(
        a.data,
        a.shape,
        b.data,
        b.shape,
        lambda x, y: float(x) * float(y),
    )

    out = Tensor(
        out_data,
        requires_grad=a.requires_grad or b.requires_grad,
        dtype=float,
        _children=(a, b),
        _op="*",
    )

    def _backward():
        if out.grad is None:
            return

        if a.requires_grad:
            raw_grad, _ = _binary_op(
                out.grad,
                out_shape,
                b.data,
                b.shape,
                lambda g, y: float(g) * float(y),
            )
            a._add_grad(_unbroadcast(raw_grad, out_shape, a.shape))

        if b.requires_grad:
            raw_grad, _ = _binary_op(
                out.grad,
                out_shape,
                a.data,
                a.shape,
                lambda g, x: float(g) * float(x),
            )
            b._add_grad(_unbroadcast(raw_grad, out_shape, b.shape))

    out._backward = _backward
    return out


def divide(a: Tensor, b) -> Tensor:
    """Element-wise division with broadcasting and gradient propagation."""
    b = Tensor._as_tensor(a, b)

    def _div(x, y):
        if float(y) == 0.0:
            raise ZeroDivisionError("Division by zero.")
        return float(x) / float(y)

    out_data, out_shape = _binary_op(a.data, a.shape, b.data, b.shape, _div)

    out = Tensor(
        out_data,
        requires_grad=a.requires_grad or b.requires_grad,
        dtype=float,
        _children=(a, b),
        _op="/",
    )

    def _backward():
        if out.grad is None:
            return

        if a.requires_grad:
            raw_grad, _ = _binary_op(
                out.grad,
                out_shape,
                b.data,
                b.shape,
                lambda g, y: float(g) / float(y),
            )
            a._add_grad(_unbroadcast(raw_grad, out_shape, a.shape))

        if b.requires_grad:
            denominator_grad, _ = _binary_op(
                a.data,
                a.shape,
                b.data,
                b.shape,
                lambda x, y: -float(x) / (float(y) ** 2),
            )

            raw_grad, _ = _binary_op(
                out.grad,
                out_shape,
                denominator_grad,
                out_shape,
                lambda g, d: float(g) * float(d),
            )
            b._add_grad(_unbroadcast(raw_grad, out_shape, b.shape))

    out._backward = _backward
    return out


def matmul(a: Tensor, b) -> Tensor:
    """Performs 2D matrix multiplication and computes matrix gradients."""
    b = Tensor._as_tensor(a, b)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul requires 2D tensors.")

    m, k1 = a.shape
    k2, n = b.shape

    if k1 != k2:
        raise ValueError("Inner dimensions must match for matmul.")

    out_data = _matmul_2d(a.data, b.data, m, k1, n)

    out = Tensor(
        out_data,
        requires_grad=a.requires_grad or b.requires_grad,
        dtype=float,
        _children=(a, b),
        _op="@",
    )

    def _backward():
        if out.grad is None:
            return

        if a.requires_grad:
            b_transposed = [[float(b.data[j][i]) for j in range(k2)] for i in range(n)]
            a._add_grad(_matmul_2d(out.grad, b_transposed, m, n, k2))

        if b.requires_grad:
            a_transposed = [[float(a.data[j][i]) for j in range(m)] for i in range(k1)]
            b._add_grad(_matmul_2d(a_transposed, out.grad, k1, m, n))

    out._backward = _backward
    return out


def power(a: Tensor, exponent: float) -> Tensor:
    """Raises each tensor element to a scalar exponent."""
    if not isinstance(exponent, (int, float)):
        raise TypeError("Exponent must be int or float.")

    out_data = _unary_op(
        a.data,
        a.shape,
        lambda x: float(x) ** float(exponent),
    )

    out = Tensor(
        out_data,
        requires_grad=a.requires_grad,
        dtype=float,
        _children=(a,),
        _op=f"**{exponent}",
    )

    def _backward():
        if out.grad is None or not a.requires_grad:
            return

        derivative = _unary_op(
            a.data,
            a.shape,
            lambda x: float(exponent) * (float(x) ** (float(exponent) - 1.0)),
        )

        grad, _ = _binary_op(
            out.grad,
            a.shape,
            derivative,
            a.shape,
            lambda g, d: float(g) * float(d),
        )

        a._add_grad(grad)

    out._backward = _backward
    return out
