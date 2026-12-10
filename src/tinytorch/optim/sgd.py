from typing import ClassVar

from tinytorch.optim.base import Optimizer


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer. base implementatiosn for now
    - Learning rate
    - Momentum
    - Dampening
    - Nesterov momentum
    - Coupled L2 weight decay
    - Parameter groups
    - Gradient zeroing (inherited)
    """

    _OPTIONS: ClassVar[set[str]] = {
        "momentum",
        "dampening",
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
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "dampening": dampening,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
        }

        # Validate defaults before initializing the base optimizer.
        self._validate_group_options(defaults)

        super().__init__(params, defaults)

    def _allowed_options(self):
        """Return all options supported by SGD."""
        return super()._allowed_options() | self._OPTIONS

    def _validate_group_options(self, group):
        """Validate SGD-specific and shared parameter-group options."""
        super()._validate_group_options(group)

        for name in ("momentum", "dampening"):
            self._validate_nonnegative(name, group[name])

        if not isinstance(group["nesterov"], bool):
            raise TypeError("nesterov must be a boolean.")

        if group["nesterov"]:
            if group["momentum"] <= 0:
                raise ValueError("Nesterov requires positive momentum.")

            if group["dampening"] != 0:
                raise ValueError("Nesterov requires zero dampening.")

    def step(self):
        """Apply one SGD optimization step."""
        # Validate all gradients before modifying any parameters.
        self._validate_all_gradients()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            dampening = group["dampening"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                # Coupled L2 weight decay: direction = gradient + weight_decay * parameter
                direction = self._tree_map2(
                    param.grad,
                    param.data,
                    lambda grad, weight, wd=weight_decay: grad + wd * weight,
                )

                # Momentum update.
                if momentum > 0:
                    state = self._get_state(param)

                    if "momentum_buffer" not in state:
                        # First momentum step uses the gradient directly.
                        buffer = self._tree_map(
                            direction,
                            lambda value: value,
                        )
                    else:
                        buffer = self._tree_map2(
                            state["momentum_buffer"],
                            direction,
                            lambda old, grad, m=momentum, d=dampening: (
                                m * old + (1.0 - d) * grad
                            ),
                        )

                    state["momentum_buffer"] = buffer

                    if nesterov:
                        direction = self._tree_map2(
                            direction,
                            buffer,
                            lambda grad, buf, m=momentum: grad + m * buf,
                        )
                    else:
                        direction = buffer

                # Parameter update:
                # parameter = parameter - lr * direction
                param.data = self._tree_map2(
                    param.data,
                    direction,
                    lambda weight, grad, rate=lr: weight - rate * grad,
                )
