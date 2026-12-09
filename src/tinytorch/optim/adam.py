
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


class Adam:
    """
    Adam optimizer for TinyTorch Tensors. basic things implemented for now
        - First and second moment estimation
        - Bias correction
        - Parameter groups
        - Coupled L2 weight decay
        - Decoupled AdamW-style weight decay
        - Gradient zeroing
    """

    _OPTIONS = {
        "lr",
        "betas",
        "eps",
        "weight_decay",
        "decoupled_weight_decay",
    }

    def __init__(
        self,
        params,
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        decoupled_weight_decay=False,
    ):
        self.defaults = {
            "lr": lr,
            "betas": self._validate_betas(betas),
            "eps": eps,
            "weight_decay": weight_decay,
            "decoupled_weight_decay": decoupled_weight_decay,
        }

        self._validate_options(self.defaults)

        self.param_groups = self._build_param_groups(params)

        self._params = [
            param
            for group in self.param_groups
            for param in group["params"]
        ]

        # Each parameter has its own independent state.
        self.state = {}

    @staticmethod
    def _validate_nonnegative(name, value):
        if not _is_number(value):
            raise TypeError(f"{name} must be a number.")

        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    @staticmethod
    def _validate_betas(betas):
        if not isinstance(betas, (tuple, list)):
            raise TypeError("betas must be a tuple or list.")

        if len(betas) != 2:
            raise ValueError("betas must contain exactly two values.")

        normalized = []

        for beta in betas:
            if not _is_number(beta):
                raise TypeError("Each beta must be a number.")

            if not math.isfinite(float(beta)) or not 0 <= beta < 1:
                raise ValueError("Each beta must satisfy 0 <= beta < 1.")

            normalized.append(float(beta))

        return tuple(normalized)

    def _validate_options(self, options):
        self._validate_nonnegative("lr", options["lr"])
        self._validate_nonnegative("weight_decay", options["weight_decay"])

        eps = options["eps"]

        if not _is_number(eps):
            raise TypeError("eps must be a number.")

        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and strictly positive.")

        self._validate_betas(options["betas"])

        if not isinstance(options["decoupled_weight_decay"], bool):
            raise TypeError("decoupled_weight_decay must be a boolean.")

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

            group["betas"] = self._validate_betas(group["betas"])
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
            raise ValueError(
                "Parameter data does not match its declared shape."
            )

        if grad_shape != param_shape:
            raise ValueError(
                f"Gradient shape {grad_shape} does not match "
                f"parameter shape {param_shape}."
            )

    def step(self):
        """Perform one Adam optimization step."""

        # Validate all gradients before modifying any parameters.
        for param in self._params:
            if param.grad is not None:
                self._validate_gradient(param)

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            decoupled = group["decoupled_weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                param_id = id(param)

                # Initialize independent moment buffers for this parameter.
                if param_id not in self.state:
                    self.state[param_id] = {
                        "step": 0,
                        "exp_avg": _tree_map(param.grad, lambda _: 0.0),
                        "exp_avg_sq": _tree_map(param.grad, lambda _: 0.0),
                    }

                state = self.state[param_id]

                state["step"] += 1
                step = state["step"]

                # Apply coupled L2 weight decay to the gradient.
                if weight_decay != 0 and not decoupled:
                    grad = _tree_map2(
                        param.grad,
                        param.data,
                        lambda g, p: g + weight_decay * p,
                    )
                else:
                    grad = param.grad

                # First moment: exponential moving average of gradients.
                state["exp_avg"] = _tree_map2(
                    state["exp_avg"],
                    grad,
                    lambda m, g: beta1 * m + (1.0 - beta1) * g,
                )

                # Second moment: exponential moving average of squared gradients.
                state["exp_avg_sq"] = _tree_map2(
                    state["exp_avg_sq"],
                    grad,
                    lambda v, g: beta2 * v + (1.0 - beta2) * g * g,
                )

                # Bias correction.
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step

                exp_avg_hat = _tree_map(
                    state["exp_avg"],
                    lambda m: m / bias_correction1,
                )

                exp_avg_sq_hat = _tree_map(
                    state["exp_avg_sq"],
                    lambda v: v / bias_correction2,
                )

                # Adaptive update: m_hat / (sqrt(v_hat) + eps).
                update = _tree_map2(
                    exp_avg_hat,
                    exp_avg_sq_hat,
                    lambda m, v: m / (math.sqrt(v) + eps),
                )

                # Decoupled AdamW-style weight decay.
                if decoupled and weight_decay != 0:
                    param.data = _tree_map(
                        param.data,
                        lambda p: p * (1.0 - lr * weight_decay),
                    )

                # Parameter update.
                param.data = _tree_map2(
                    param.data,
                    update,
                    lambda p, u: p - lr * u,
                )

    def zero_grad(self, set_to_none=False):
        """Clear parameter gradients without resetting Adam's moments."""

        if not isinstance(set_to_none, bool):
            raise TypeError("set_to_none must be a boolean.")

        for param in self._params:
            if param.grad is None:
                continue

            if set_to_none:
                param.grad = None
            else:
                param.grad = _tree_map(param.grad, lambda _: 0.0)
