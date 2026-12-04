
"""
Reverse-mode automatic differentiation engine.

Responsibilities:
- Topological graph traversal
- Gradient shape validation
- Gradient accumulation
- Reverse-mode backward propagation
"""


def _shape_of(data):
    """Infer shape of nested lists/tuples or scalar data."""
    if not isinstance(data, (list, tuple)):
        return ()

    if len(data) == 0:
        return (0,)

    first_shape = _shape_of(data[0])

    for item in data[1:]:
        if _shape_of(item) != first_shape:
            raise ValueError("Ragged gradient data is not supported.")

    return (len(data),) + first_shape


def _cast_grad(data):
    """Recursively cast gradient values to float."""
    if isinstance(data, (list, tuple)):
        return [_cast_grad(item) for item in data]

    if isinstance(data, (int, float)):
        return float(data)

    raise TypeError(
        f"Gradient must contain numeric values, got {type(data).__name__}."
    )


def validate_grad(tensor, grad):
    """
    Validate and normalize an upstream gradient.

    The gradient must have exactly the same shape as the output tensor.
    Scalar outputs can receive a scalar gradient.
    """
    if hasattr(grad, "data"):
        grad = grad.data

    grad_shape = _shape_of(grad)

    if grad_shape != tensor.shape:
        raise ValueError(
            f"Gradient shape mismatch: expected {tensor.shape}, "
            f"got {grad_shape}."
        )

    return _cast_grad(grad)


def topological_sort(output):
    """
    Return all nodes in dependency order.

    Parents appear before the nodes that depend on them.
    Uses object identity to avoid revisiting shared graph nodes.
    """
    topo = []
    visited = set()

    def visit(node):
        node_id = id(node)

        if node_id in visited:
            return

        visited.add(node_id)

        for parent in node._prev:
            visit(parent)

        topo.append(node)

    visit(output)

    return topo


def accumulate_grad(tensor, grad):
    """
    Accumulate a gradient into a tensor.

    Multiple computational paths can contribute gradients
    to the same tensor.
    """
    if not tensor.requires_grad:
        return

    grad = validate_grad(tensor, grad)

    tensor._add_grad(grad)


def zero_grad(tensor):
    """Reset the accumulated gradient of a tensor."""
    tensor.grad = None


def backward(output, grad=None):
    """
    Execute reverse-mode automatic differentiation.

    Args:
        output:
            Tensor at which backward propagation begins.

        grad:
            Optional upstream gradient. Required for non-scalar outputs.

    The graph is traversed in reverse topological order.
    Each node's local _backward function propagates gradients
    to its parents.
    """
    if not output.requires_grad:
        raise RuntimeError(
            "Cannot call backward() when requires_grad=False."
        )

    # 1. Validate or initialize the upstream gradient.
    if grad is None:
        if output.ndim != 0:
            raise RuntimeError(
                "grad is required for non-scalar backward()."
            )

        grad = 1.0

    grad = validate_grad(output, grad)

    # 2. Build computation graph.
    topo = topological_sort(output)

    # 3. Clear stale intermediate gradients.
    #    Preserve accumulated gradients on leaf tensors.
    for node in topo:
        if node._prev:
            node.grad = None

    # 4. Seed the output gradient.
    #    If output is a leaf, accumulate rather than overwrite.
    if output._prev:
        output.grad = grad
    else:
        accumulate_grad(output, grad)

    # 5. Traverse graph in reverse dependency order.
    for node in reversed(topo):
        node._backward()
