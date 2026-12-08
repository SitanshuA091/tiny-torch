import math
from numbers import Real

from tinytorch.tensor import Tensor


def _is_sequence(value):
    return isinstance(value, (list, tuple))


def _is_number(value):
    return isinstance(value, Real) and not isinstance(value, bool)


def _tree_shape(value):
    """Get the shape of a nested list/tuple or scalar."""
    if _is_sequence(value):
        if not value:
            return (0,)

        child_shape = _tree_shape(value[0])

        for item in value[1:]:
            if _tree_shape(item) != child_shape:
                raise ValueError("Ragged tensor structures are not supported.")

        return (len(value),) + child_shape

    if not _is_number(value):
        raise TypeError("Tensor values and gradients must be numeric.")

    return ()


def _tree_map(value, fn):
    if _is_sequence(value):
        return [_tree_map(item, fn) for item in value]

    return fn(value)


def _tree_map2(a, b, fn):
    if _is_sequence(a) and _is_sequence(b):
        if len(a) != len(b):
            raise ValueError("Tensor structures must have matching shapes.")

        return [_tree_map2(x, y, fn) for x, y in zip(a, b)]

    if _is_sequence(a) or _is_sequence(b):
        raise ValueError("Tensor structures must have matching shapes.")

    return fn(a, b)


class SGD:
    """
    Stochastic Gradient Descent optimizer. basic things implemented for now
        - Learning rate
        - Momentum
        - Dampening
        - Nesterov momentum
        - Weight decay
        - Parameter groups
        - Gradient zeroing
    """

    _OPTIONS = {
        "lr",
        "momentum",
        "dampening",
        "weight_decay",
        "nesterov",
    }

    def __init__(
        self,
        params,
        lr=0.01,
        momentum=0.0,
        dampening=0.0,
        weight_decay=0.0,
        nesterov=False,
    ):
        self.defaults = {
            "lr": lr,
            "momentum": momentum,
            "dampening": dampening,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
        }

        self._validate_options(self.defaults)

        self.param_groups = self._build_param_groups(params)
        self._params = [
            param
            for group in self.param_groups
            for param in group["params"]
        ]

        # State is keyed by parameter identity.
        # Each optimizer owns its own independent state.
        self.state = {}

    @staticmethod
    def _validate_nonnegative(name, value):
        if not _is_number(value):
            raise TypeError(f"{name} must be a number.")

        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    def _validate_options(self, options):
        for name in ("lr", "momentum", "dampening", "weight_decay"):
            self._validate_nonnegative(name, options[name])

        if not isinstance(options["nesterov"], bool):
            raise TypeError("nesterov must be a boolean.")

        if options["nesterov"]:
            if options["momentum"] <= 0:
                raise ValueError("Nesterov requires positive momentum.")

            if options["dampening"] != 0:
                raise ValueError("Nesterov requires zero dampening.")

    def _validate_params(self, params):
        try:
            params = list(params)
        except TypeError as exc:
            raise TypeError("params must be an iterable of Tensors.") from exc

        if not params:
            raise ValueError("Parameter group cannot be empty.")

        for param in params:
            if not isinstance(param, Tensor):
                raise TypeError("Optimizer parameters must be Tensor objects.")

        return params

    def _build_param_groups(self, params):
        if isinstance(params, dict):
            specifications = [params]
        else:
            try:
                specifications = list(params)
            except TypeError as exc:
                raise TypeError(
                    "params must be an iterable of Tensors or parameter groups."
                ) from exc

        if not specifications:
            raise ValueError("Optimizer requires at least one parameter.")

        if all(isinstance(item, dict) for item in specifications):
            raw_groups = specifications
        elif any(isinstance(item, dict) for item in specifications):
            raise TypeError("Do not mix Tensors and parameter-group dictionaries.")
        else:
            raw_groups = [{"params": specifications}]

        groups = []
        seen = set()

        for specification in raw_groups:
            if "params" not in specification:
                raise ValueError("Each parameter group must contain 'params'.")

            unknown = set(specification) - self._OPTIONS - {"params"}
            if unknown:
                raise TypeError(f"Unknown parameter group options: {unknown}")

            group = {
                "params": self._validate_params(specification["params"]),
                **self.defaults,
            }

            for option in self._OPTIONS:
                if option in specification:
                    group[option] = specification[option]

            self._validate_options(group)

            for param in group["params"]:
                param_id = id(param)

                if param_id in seen:
                    raise ValueError("A parameter cannot appear more than once.")

                seen.add(param_id)

            groups.append(group)

        return groups

    @staticmethod
    def _validate_gradient(param):
        param_shape = tuple(param.shape)
        data_shape = _tree_shape(param.data)
        grad_shape = _tree_shape(param.grad)

        if data_shape != param_shape:
            raise ValueError("Parameter data does not match its declared shape.")

        if grad_shape != param_shape:
            raise ValueError(
                f"Gradient shape {grad_shape} does not match "
                f"parameter shape {param_shape}."
            )

    def step(self):
        """Apply one optimization step."""

        # Validate every available gradient before modifying any parameters.
        for param in self._params:
            if param.grad is not None:
                self._validate_gradient(param)

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            dampening = group["dampening"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                # Coupled L2 weight decay.
                direction = _tree_map2(
                    param.grad,
                    param.data,
                    lambda grad, weight: grad + weight_decay * weight,
                )

                # Momentum update.
                if momentum > 0:
                    param_id = id(param)
                    state = self.state.setdefault(param_id, {})

                    if "momentum_buffer" not in state:
                        # First momentum step uses the gradient directly.
                        buffer = _tree_map(direction, lambda value: value)
                    else:
                        buffer = _tree_map2(
                            state["momentum_buffer"],
                            direction,
                            lambda old, grad: (
                                momentum * old
                                + (1.0 - dampening) * grad
                            ),
                        )

                    state["momentum_buffer"] = buffer

                    if nesterov:
                        direction = _tree_map2(
                            direction,
                            buffer,
                            lambda grad, buf: grad + momentum * buf,
                        )
                    else:
                        direction = buffer

                # Parameter update.
                param.data = _tree_map2(
                    param.data,
                    direction,
                    lambda weight, grad: weight - lr * grad,
                )

    def zero_grad(self, set_to_none=False):
        """
        Clear parameter gradients.
        By default, existing gradients are replaced with zeros.
        Use set_to_none=True to set them to None instead.
        """
        if not isinstance(set_to_none, bool):
            raise TypeError("set_to_none must be a boolean.")

        for param in self._params:
            if param.grad is None:
                continue

            if set_to_none:
                param.grad = None
            else:
                param.grad = _tree_map(param.grad, lambda _: 0.0)