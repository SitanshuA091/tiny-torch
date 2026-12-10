import math
from typing import ClassVar

from tinytorch.optim.base import Optimizer


class Adam(Optimizer):
    """
    Adam optimizer for TinyTorch Tensors.

    Implements:
        - First and second moment estimation
        - Bias correction
        - Adaptive learning rates
        - Coupled L2 weight decay
        - Decoupled AdamW-style weight decay
        - Parameter groups
    """

    _OPTIONS: ClassVar[set[str]] = {
        "betas",
        "eps",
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
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "decoupled_weight_decay": decoupled_weight_decay,
        }

        super().__init__(params, defaults)

    def _allowed_options(self):
        """Return common and Adam-specific parameter group options."""
        return self._COMMON_OPTIONS | self._OPTIONS

    @staticmethod
    def _validate_betas(betas):
        if not isinstance(betas, (tuple, list)):
            raise TypeError("betas must be a tuple or list.")

        if len(betas) != 2:
            raise ValueError("betas must contain exactly two values.")

        normalized = []

        for beta in betas:
            if not Optimizer._is_number(beta):
                raise TypeError("Each beta must be a number.")

            if not math.isfinite(float(beta)) or not 0 <= beta < 1:
                raise ValueError("Each beta must satisfy 0 <= beta < 1.")

            normalized.append(float(beta))

        return tuple(normalized)

    def _validate_group_options(self, group):
        """Validate common options and Adam-specific options."""
        super()._validate_group_options(group)

        group["betas"] = self._validate_betas(group["betas"])

        eps = group["eps"]

        if not self._is_number(eps):
            raise TypeError("eps must be a number.")

        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and strictly positive.")

        if not isinstance(group["decoupled_weight_decay"], bool):
            raise TypeError("decoupled_weight_decay must be a boolean.")

    def step(self):
        """Perform one Adam optimization step."""

        # Validate every gradient before modifying any parameter.
        self._validate_all_gradients()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            decoupled = group["decoupled_weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                # Get this parameter's independent optimizer state.
                state = self._get_state(param)

                if not state:
                    state.update(
                        {
                            "step": 0,
                            "exp_avg": self._tree_map(
                                param.grad,
                                lambda _: 0.0,
                            ),
                            "exp_avg_sq": self._tree_map(
                                param.grad,
                                lambda _: 0.0,
                            ),
                        }
                    )

                state["step"] += 1
                step = state["step"]

                # Coupled L2 weight decay.
                if weight_decay != 0 and not decoupled:
                    grad = self._tree_map2(
                        param.grad,
                        param.data,
                        lambda g, p, wd=weight_decay: g + wd * p,
                    )
                else:
                    grad = param.grad

                # First moment estimation.
                state["exp_avg"] = self._tree_map2(
                    state["exp_avg"],
                    grad,
                    lambda m, g, b1=beta1: b1 * m + (1.0 - b1) * g,
                )

                # Second moment estimation.
                state["exp_avg_sq"] = self._tree_map2(
                    state["exp_avg_sq"],
                    grad,
                    lambda v, g, b2=beta2: b2 * v + (1.0 - b2) * g * g,
                )

                # Bias correction.
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step

                exp_avg_hat = self._tree_map(
                    state["exp_avg"],
                    lambda m, bc1=bias_correction1: m / bc1,
                )

                exp_avg_sq_hat = self._tree_map(
                    state["exp_avg_sq"],
                    lambda v, bc2=bias_correction2: v / bc2,
                )

                # Adaptive update.
                update = self._tree_map2(
                    exp_avg_hat,
                    exp_avg_sq_hat,
                    lambda m, v, epsilon=eps: m / (math.sqrt(v) + epsilon),
                )

                # Decoupled AdamW-style weight decay.
                if decoupled and weight_decay != 0:
                    param.data = self._tree_map(
                        param.data,
                        lambda p, rate=lr, wd=weight_decay: p * (1.0 - rate * wd),
                    )

                # Apply parameter update.
                param.data = self._tree_map2(
                    param.data,
                    update,
                    lambda p, u, rate=lr: p - rate * u,
                )
