
import math
from numbers import Real

from tinytorch.tensor import Tensor


class Optimizer:
    """
    Base class for TinyTorch optimizers.

    Shared responsibilities:
        - Parameter validation
        - Parameter groups
        - Common hyperparameter validation
        - Gradient shape validation
        - Gradient zeroing
        - Per-parameter optimizer state
        - Parameter tracking
        - Tensor structure utilities
    """

    _COMMON_OPTIONS = {
        "lr",
        "weight_decay",
    }

    def __init__(self, params, defaults):
        self.defaults = dict(defaults)

        # Polymorphic validation: subclasses can validate
        # their own hyperparameters here.
        self._validate_group_options(self.defaults)

        self.param_groups = self._build_param_groups(params)

        self._params = [
            param
            for group in self.param_groups
            for param in group["params"]
        ]

        # Each optimizer maintains independent parameter state.
        self.state = {}

    # --------------------------------------------------
    # Common validation
    # --------------------------------------------------

    @staticmethod
    def _is_number(value):
        return isinstance(value, Real) and not isinstance(value, bool)

    @classmethod
    def _validate_nonnegative(cls, name, value):
        if not cls._is_number(value):
            raise TypeError(f"{name} must be a number.")

        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(
                f"{name} must be finite and non-negative."
            )

    @classmethod
    def _validate_common_options(cls, options):
        cls._validate_nonnegative("lr", options["lr"])
        cls._validate_nonnegative(
            "weight_decay",
            options["weight_decay"],
        )

    # --------------------------------------------------
    # Parameter validation
    # --------------------------------------------------

    def _validate_params(self, params):
        try:
            params = list(params)
        except TypeError as exc:
            raise TypeError(
                "params must be an iterable of Tensors."
            ) from exc

        if not params:
            raise ValueError("Parameter group cannot be empty.")

        for param in params:
            if not isinstance(param, Tensor):
                raise TypeError(
                    "Optimizer parameters must be Tensor objects."
                )

        return params

    # --------------------------------------------------
    # Parameter groups
    # --------------------------------------------------

    def _build_param_groups(self, params):
        if isinstance(params, dict):
            specifications = [params]
        else:
            try:
                specifications = list(params)
            except TypeError as exc:
                raise TypeError(
                    "params must be an iterable of Tensors "
                    "or parameter groups."
                ) from exc

        if not specifications:
            raise ValueError(
                "Optimizer requires at least one parameter."
            )

        if all(isinstance(item, dict) for item in specifications):
            raw_groups = specifications

        elif any(isinstance(item, dict) for item in specifications):
            raise TypeError(
                "Do not mix Tensors and parameter-group dictionaries."
            )

        else:
            raw_groups = [{"params": specifications}]

        groups = []
        seen = set()
        allowed_options = self._allowed_options()

        for specification in raw_groups:
            if "params" not in specification:
                raise ValueError(
                    "Each parameter group must contain 'params'."
                )

            unknown = (
                set(specification)
                - allowed_options
                - {"params"}
            )

            if unknown:
                raise TypeError(
                    f"Unknown parameter group options: {unknown}"
                )

            group = {
                "params": self._validate_params(
                    specification["params"]
                ),
                **self.defaults,
            }

            for option in allowed_options:
                if option in specification:
                    group[option] = specification[option]

            # Validate merged defaults and group-specific options.
            self._validate_group_options(group)

            for param in group["params"]:
                param_id = id(param)

                if param_id in seen:
                    raise ValueError(
                        "A parameter cannot appear more than once."
                    )

                seen.add(param_id)

            groups.append(group)

        return groups

    def _allowed_options(self):
        """
        Return options accepted by this optimizer.

        Subclasses should extend this set with their
        optimizer-specific hyperparameters.
        """
        return self._COMMON_OPTIONS

    def _validate_group_options(self, group):
        """
        Validate common options.

        Subclasses can override this method to validate
        their own hyperparameters.
        """
        self._validate_common_options(group)

    # --------------------------------------------------
    # Tensor structure utilities
    # --------------------------------------------------

    @staticmethod
    def _is_sequence(value):
        return isinstance(value, (list, tuple))

    @classmethod
    def _tree_shape(cls, value):
        """Get the shape of a nested list/tuple or scalar."""

        if cls._is_sequence(value):
            if not value:
                return (0,)

            child_shape = cls._tree_shape(value[0])

            for item in value[1:]:
                if cls._tree_shape(item) != child_shape:
                    raise ValueError(
                        "Ragged tensor structures are not supported."
                    )

            return (len(value),) + child_shape

        if not cls._is_number(value):
            raise TypeError(
                "Tensor values and gradients must be numeric."
            )

        return ()

    @classmethod
    def _tree_map(cls, value, fn):
        """Apply a function to every scalar in a nested structure."""

        if cls._is_sequence(value):
            return [
                cls._tree_map(item, fn)
                for item in value
            ]

        return fn(value)

    @classmethod
    def _tree_map2(cls, a, b, fn):
        """Apply a function element-wise to two nested structures."""

        if cls._is_sequence(a) and cls._is_sequence(b):
            if len(a) != len(b):
                raise ValueError(
                    "Tensor structures must have matching shapes."
                )

            return [
                cls._tree_map2(x, y, fn)
                for x, y in zip(a, b)
            ]

        if cls._is_sequence(a) or cls._is_sequence(b):
            raise ValueError(
                "Tensor structures must have matching shapes."
            )

        if not cls._is_number(a) or not cls._is_number(b):
            raise TypeError(
                "Tensor values must be numeric."
            )

        return fn(a, b)

    # --------------------------------------------------
    # Gradient validation
    # --------------------------------------------------

    @classmethod
    def _validate_gradient(cls, param):
        param_shape = tuple(param.shape)
        data_shape = cls._tree_shape(param.data)
        grad_shape = cls._tree_shape(param.grad)

        if data_shape != param_shape:
            raise ValueError(
                "Parameter data does not match its declared shape."
            )

        if grad_shape != param_shape:
            raise ValueError(
                f"Gradient shape {grad_shape} does not match "
                f"parameter shape {param_shape}."
            )

    def _validate_all_gradients(self):
        """
        Validate all available gradients before parameter updates.

        Prevents partial updates when a later parameter has
        an invalid gradient.
        """
        for param in self._params:
            if param.grad is not None:
                self._validate_gradient(param)

    # --------------------------------------------------
    # State management
    # --------------------------------------------------

    def _get_state(self, param):
        """
        Retrieve or create state for an individual parameter.

        Subclasses define their own state initialization.
        """
        param_id = id(param)

        if param_id not in self.state:
            self.state[param_id] = {}

        return self.state[param_id]

    # --------------------------------------------------
    # Gradient management
    # --------------------------------------------------

    def zero_grad(self, set_to_none=False):
        """
        Clear gradients for all managed parameters.

        set_to_none=False:
            Replace existing gradients with zeros.

        set_to_none=True:
            Set existing gradients to None.

        Does not reset optimizer state.
        """
        if not isinstance(set_to_none, bool):
            raise TypeError(
                "set_to_none must be a boolean."
            )

        for param in self._params:
            if param.grad is None:
                continue

            if set_to_none:
                param.grad = None
            else:
                param.grad = self._tree_map(
                    param.grad,
                    lambda _: 0.0,
                )

    # --------------------------------------------------
    # Optimizer interface
    # --------------------------------------------------

    def step(self):
        """
        Apply an optimization step.

        Must be implemented by subclasses.
        """
        raise NotImplementedError(
            "Optimizer subclasses must implement step()."
        )

    def __repr__(self):
        optimizer_name = self.__class__.__name__

        return (
            f"{optimizer_name}("
            f"parameter_groups={len(self.param_groups)}, "
            f"parameters={len(self._params)})"
        )
