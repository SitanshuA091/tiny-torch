"""This Tensor object should ideally represent
- Numerical data.
- Its shape and dimensionality.
- Its data type.
- The operations that can be performed on it.
- Whether gradients should be tracked.
- Its gradient, if one is accumulated.
- Its relationship with the computation graph.
planned methods inside class :
shape	Return tensor dimensions
ndim	Number of dimensions
size	Number of elements
dtype	Data type
__repr__	Human-readable representation
__add__	Addition
__sub__	Subtraction
__mul__	Element-wise multiplication
__truediv__	Division
__matmul__	Matrix multiplication
__pow__	Power operation
__neg__	Negation

And their reverse operations:
- __radd__
- __rsub__
- __rmul__
- __rtruediv__"""

def _is_seq(x) -> bool:
    """Checks if x is a list or tuple. Prevents treating strings or arbitrary iterables as tensor axes."""
    return isinstance(x, (list, tuple))


def _shape_of(data) -> tuple:
    """Recursively finds the dimension tuple of nested data and rejects ragged sequences. Returns () for scalar values."""
    if not _is_seq(data):
        return ()
    if len(data) == 0:
        return (0,)
    first = _shape_of(data[0])
    for item in data[1:]:
        if _shape_of(item) != first:
            raise ValueError("Ragged sequences are not allowed.")
    return (len(data),) + first


def _dtype_of(data) -> type:
    """Infers whether tensor values should be int or float. Promotes to float whenever any element is a float."""
    if not _is_seq(data):
        if isinstance(data, bool):
            return int
        if isinstance(data, (int, float)):
            return type(data)
        raise TypeError("Unsupported scalar type.")
    if len(data) == 0:
        return float
    for item in data:
        if _dtype_of(item) is float:
            return float
    return int


def _cast(data, dtype: type):
    """Recursively converts every scalar element to dtype. Keeps nested data consistent with the tensor's dtype."""
    if not _is_seq(data):
        return dtype(data)
    return [_cast(item, dtype) for item in data]


def _zeros(shape: tuple, dtype: type = float):
    """Builds a zero-filled nested list matching shape. Used when accumulating values along an axis."""
    if len(shape) == 0:
        return dtype(0)
    return [_zeros(shape[1:], dtype) for _ in range(shape[0])]


def _broadcast_shape(s1: tuple, s2: tuple) -> tuple:
    """Computes the broadcast output shape for two dimension tuples. Raises ValueError if their dimensions conflict."""
    n = max(len(s1), len(s2))
    p1 = (1,) * (n - len(s1)) + s1
    p2 = (1,) * (n - len(s2)) + s2
    out = []
    for d1, d2 in zip(p1, p2):
        if d1 == d2 or d1 == 1 or d2 == 1:
            out.append(max(d1, d2))
        else:
            raise ValueError(f"Cannot broadcast {s1} and {s2}.")
    return tuple(out)


def _expand(data, src_shape: tuple, tgt_shape: tuple):
    """Expands nested data along size-1 or prepended axes to match tgt_shape. Copies branches instead of sharing mutable references."""
    if src_shape == tgt_shape:
        return _cast(data, _dtype_of(data))

    diff = len(tgt_shape) - len(src_shape)
    cur_data = data
    for _ in range(diff):
        cur_data = [cur_data]
    cur_shape = (1,) * diff + src_shape

    def _tile(node, s_cur: tuple, s_tgt: tuple):
        if len(s_tgt) == 0:
            return _cast(node, float if isinstance(node, float) else type(node))
        n_out = s_tgt[0]
        if s_cur[0] == 1 and n_out > 1:
            sub = _tile(node[0], s_cur[1:], s_tgt[1:])
            return [_cast(sub, _dtype_of(sub)) for _ in range(n_out)]
        return [_tile(node[i], s_cur[1:], s_tgt[1:]) for i in range(n_out)]

    return _tile(cur_data, cur_shape, tgt_shape)


def _binary_op(a_data, a_shape: tuple, b_data, b_shape: tuple, fn):
    """Broadcasts two operands to a common shape and applies fn element-wise. Keeps binary operator implementations concise."""
    out_shape = _broadcast_shape(a_shape, b_shape)
    ea = _expand(a_data, a_shape, out_shape)
    eb = _expand(b_data, b_shape, out_shape)

    def _apply(x, y, shp: tuple):
        if len(shp) == 0:
            return fn(x, y)
        return [_apply(x[i], y[i], shp[1:]) for i in range(shp[0])]

    return _apply(ea, eb, out_shape), out_shape


def _unary_op(data, shape: tuple, fn):
    """Applies fn element-wise across nested data of a given shape. Avoids repeating recursion in unary and derivative math."""
    if len(shape) == 0:
        return fn(data)
    return [_unary_op(data[i], shape[1:], fn) for i in range(shape[0])]


def _sum_axis(data, shape: tuple, axis: int, keep_dim: bool = False):
    """Sums nested elements along a single axis, optionally keeping a size-1 dimension. Supports collapsing broadcasted axes during backward passes."""
    if axis == 0:
        acc = _zeros(shape[1:], float)
        for i in range(shape[0]):
            acc, _ = _binary_op(acc, shape[1:], data[i], shape[1:], lambda x, y: float(x) + float(y))
        if keep_dim:
            return [acc], (1,) + shape[1:]
        return acc, shape[1:]

    out = []
    out_sub_shape = None
    for i in range(shape[0]):
        reduced, sub_shape = _sum_axis(data[i], shape[1:], axis - 1, keep_dim=keep_dim)
        out.append(reduced)
        out_sub_shape = sub_shape
    return out, (shape[0],) + out_sub_shape


def _unbroadcast(grad, grad_shape: tuple, target_shape: tuple):
    """Reduces an upstream gradient back to target_shape after broadcasting. Sums extra leading axes and size-1 broadcast axes."""
    if grad_shape == target_shape:
        return grad
    if len(target_shape) == 0:
        total = 0.0

        def _sum_all(node, shp: tuple):
            nonlocal total
            if len(shp) == 0:
                total += float(node)
                return
            for i in range(shp[0]):
                _sum_all(node[i], shp[1:])

        _sum_all(grad, grad_shape)
        return total

    cur = grad
    cur_shape = grad_shape
    diff = len(cur_shape) - len(target_shape)

    for _ in range(diff):
        cur, cur_shape = _sum_axis(cur, cur_shape, axis=0, keep_dim=False)

    for axis in range(len(target_shape)):
        if target_shape[axis] == 1 and cur_shape[axis] > 1:
            cur, cur_shape = _sum_axis(cur, cur_shape, axis=axis, keep_dim=True)

    return cur


def _matmul_2d(a: list, b: list, m: int, k: int, n: int) -> list:
    """Multiplies an (m, k) matrix by a (k, n) matrix to produce an (m, n) result. Used by both matrix multiplication and its backward pass."""
    out = [[0.0 for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k):
                s += float(a[i][p]) * float(b[p][j])
            out[i][j] = s
    return out


class Tensor:
    def __init__(self, data, requires_grad: bool = False, dtype: type = None, _children=(), _op: str = ""):
        if isinstance(data, Tensor):
            raw = data.data
            dt = dtype if dtype is not None else data.dtype
        else:
            raw = data
            dt = dtype if dtype is not None else _dtype_of(raw)

        self._shape = _shape_of(raw)
        self._dtype = dt
        self.data = _cast(raw, self._dtype)
        self.requires_grad = bool(requires_grad)
        self.grad = None

        self._backward = lambda: None
        self._prev = list(_children)
        self._op = _op

    @property
    def shape(self) -> tuple:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        total = 1
        for d in self._shape:
            total *= d
        return total

    @property
    def dtype(self) -> type:
        return self._dtype

    def __repr__(self) -> str:
        return (
            f"Tensor(data={self.data!r}, shape={self.shape}, "
            f"dtype={self.dtype.__name__}, requires_grad={self.requires_grad})"
        )

    def zero_grad(self) -> None:
        self.grad = None

    def _add_grad(self, delta) -> None:
        if self.grad is None:
            self.grad = delta
        else:
            self.grad, _ = _binary_op(self.grad, self.shape, delta, self.shape, lambda x, y: float(x) + float(y))

    def backward(self, grad=None) -> None:
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() when requires_grad=False.")
        if grad is None:
            if self.ndim != 0:
                raise RuntimeError("grad is required for non-scalar backward().")
            grad = 1.0

        topo = []
        visited = []

        def _build(node: "Tensor") -> None:
            if node not in visited:
                visited.append(node)
                for parent in node._prev:
                    _build(parent)
                topo.append(node)

        _build(self)
        self.grad = _cast(grad, float) if self.ndim > 0 else float(grad)

        for node in reversed(topo):
            node._backward()

    def _as_tensor(self, other) -> "Tensor":
        if isinstance(other, Tensor):
            return other
        return Tensor(other, requires_grad=False)

    def __add__(self, other) -> "Tensor":
        other_t = self._as_tensor(other)
        out_data, out_shape = _binary_op(self.data, self.shape, other_t.data, other_t.shape, lambda a, b: float(a) + float(b))
        out = Tensor(out_data, requires_grad=self.requires_grad or other_t.requires_grad, dtype=float, _children=(self, other_t), _op="+")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._add_grad(_unbroadcast(out.grad, out_shape, self.shape))
            if other_t.requires_grad:
                other_t._add_grad(_unbroadcast(out.grad, out_shape, other_t.shape))

        out._backward = _backward
        return out

    def __sub__(self, other) -> "Tensor":
        other_t = self._as_tensor(other)
        out_data, out_shape = _binary_op(self.data, self.shape, other_t.data, other_t.shape, lambda a, b: float(a) - float(b))
        out = Tensor(out_data, requires_grad=self.requires_grad or other_t.requires_grad, dtype=float, _children=(self, other_t), _op="-")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._add_grad(_unbroadcast(out.grad, out_shape, self.shape))
            if other_t.requires_grad:
                neg_g = _unary_op(out.grad, out_shape, lambda g: -float(g))
                other_t._add_grad(_unbroadcast(neg_g, out_shape, other_t.shape))

        out._backward = _backward
        return out

    def __mul__(self, other) -> "Tensor":
        other_t = self._as_tensor(other)
        out_data, out_shape = _binary_op(self.data, self.shape, other_t.data, other_t.shape, lambda a, b: float(a) * float(b))
        out = Tensor(out_data, requires_grad=self.requires_grad or other_t.requires_grad, dtype=float, _children=(self, other_t), _op="*")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                raw_g, _ = _binary_op(out.grad, out_shape, other_t.data, other_t.shape, lambda g, b: float(g) * float(b))
                self._add_grad(_unbroadcast(raw_g, out_shape, self.shape))
            if other_t.requires_grad:
                raw_g, _ = _binary_op(out.grad, out_shape, self.data, self.shape, lambda g, a: float(g) * float(a))
                other_t._add_grad(_unbroadcast(raw_g, out_shape, other_t.shape))

        out._backward = _backward
        return out

    def __truediv__(self, other) -> "Tensor":
        other_t = self._as_tensor(other)

        def _div(a, b) -> float:
            if float(b) == 0.0:
                raise ZeroDivisionError("Division by zero.")
            return float(a) / float(b)

        out_data, out_shape = _binary_op(self.data, self.shape, other_t.data, other_t.shape, _div)
        out = Tensor(out_data, requires_grad=self.requires_grad or other_t.requires_grad, dtype=float, _children=(self, other_t), _op="/")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                raw_g, _ = _binary_op(out.grad, out_shape, other_t.data, other_t.shape, lambda g, b: float(g) / float(b))
                self._add_grad(_unbroadcast(raw_g, out_shape, self.shape))
            if other_t.requires_grad:
                db, _ = _binary_op(self.data, self.shape, other_t.data, other_t.shape, lambda a, b: -float(a) / (float(b) ** 2))
                raw_g, _ = _binary_op(out.grad, out_shape, db, out_shape, lambda g, d: float(g) * float(d))
                other_t._add_grad(_unbroadcast(raw_g, out_shape, other_t.shape))

        out._backward = _backward
        return out

    def __matmul__(self, other) -> "Tensor":
        other_t = self._as_tensor(other)
        if self.ndim != 2 or other_t.ndim != 2:
            raise ValueError("matmul requires 2D tensors.")
        m, k1 = self.shape
        k2, n = other_t.shape
        if k1 != k2:
            raise ValueError("Inner dimensions must match for matmul.")

        out_data = _matmul_2d(self.data, other_t.data, m, k1, n)
        out = Tensor(out_data, requires_grad=self.requires_grad or other_t.requires_grad, dtype=float, _children=(self, other_t), _op="@")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                b_t = [[float(other_t.data[j][i]) for j in range(k2)] for i in range(n)]
                self._add_grad(_matmul_2d(out.grad, b_t, m, n, k2))
            if other_t.requires_grad:
                a_t = [[float(self.data[j][i]) for j in range(m)] for i in range(k1)]
                other_t._add_grad(_matmul_2d(a_t, out.grad, k1, m, n))

        out._backward = _backward
        return out

    def __pow__(self, exponent) -> "Tensor":
        if not isinstance(exponent, (int, float)):
            raise TypeError("Exponent must be int or float.")
        out_data = _unary_op(self.data, self.shape, lambda x: float(x) ** float(exponent))
        out = Tensor(out_data, requires_grad=self.requires_grad, dtype=float, _children=(self,), _op=f"**{exponent}")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            deriv = _unary_op(self.data, self.shape, lambda x: float(exponent) * (float(x) ** (float(exponent) - 1.0)))
            g_self, _ = _binary_op(out.grad, self.shape, deriv, self.shape, lambda g, d: float(g) * float(d))
            self._add_grad(g_self)

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        out_data = _unary_op(self.data, self.shape, lambda x: -float(x))
        out = Tensor(out_data, requires_grad=self.requires_grad, dtype=float, _children=(self,), _op="neg")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._add_grad(_unary_op(out.grad, self.shape, lambda g: -float(g)))

        out._backward = _backward
        return out

    def __radd__(self, other) -> "Tensor":
        return self._as_tensor(other).__add__(self)

    def __rsub__(self, other) -> "Tensor":
        return self._as_tensor(other).__sub__(self)

    def __rmul__(self, other) -> "Tensor":
        return self._as_tensor(other).__mul__(self)

    def __rtruediv__(self, other) -> "Tensor":
        return self._as_tensor(other).__truediv__(self)


tensor = Tensor