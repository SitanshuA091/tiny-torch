import math
from numbers import Real

from tinytorch.nn.modules import Module
from tinytorch.tensor import Tensor


def _flatten(value):
    if not isinstance(value, (list, tuple)):
        return [value]

    result = []
    for item in value:
        result.extend(_flatten(item))

    return result


def _shape(value):
    if not isinstance(value, (list, tuple)):
        return ()

    if not value:
        return (0,)

    child_shape = _shape(value[0])

    if any(_shape(item) != child_shape for item in value):
        raise ValueError("Ragged sequences are not supported.")

    return (len(value),) + child_shape


def _unflatten(values, shape):
    iterator = iter(values)

    def build(dimensions):
        if not dimensions:
            return next(iterator)

        return [build(dimensions[1:]) for _ in range(dimensions[0])]

    return build(shape)


def _to_data(value):
    return value.data if isinstance(value, Tensor) else value


def _validate_prediction(prediction):
    if not isinstance(prediction, Tensor):
        raise TypeError("Prediction must be a Tensor.")

    if prediction.shape == ():
        raise ValueError("Prediction must contain at least one dimension.")

    values = _flatten(prediction.data)

    if not values:
        raise ValueError("Prediction cannot be empty.")

    if any(not isinstance(value, Real) or isinstance(value, bool) for value in values):
        raise TypeError("Predictions must contain numeric values.")

    if any(not math.isfinite(value) for value in values):
        raise ValueError("Predictions must contain finite values.")


def _validate_same_shape(prediction, target):
    target_data = _to_data(target)

    if _shape(target_data) != prediction.shape:
        raise ValueError(
            f"Target shape {_shape(target_data)} does not match "
            f"prediction shape {prediction.shape}."
        )

    values = _flatten(target_data)

    if any(not isinstance(value, Real) or isinstance(value, bool) for value in values):
        raise TypeError("Targets must contain numeric values.")

    if any(not math.isfinite(value) for value in values):
        raise ValueError("Targets must contain finite values.")

    return target_data


def _make_loss(prediction, loss_value, gradient):
    """Create a scalar loss Tensor with a custom backward function."""
    output = Tensor(
        loss_value,
        requires_grad=prediction.requires_grad,
    )

    output._prev = {prediction}
    output._op = "loss"

    def _backward():
        if not prediction.requires_grad or output.grad is None:
            return

        upstream = output.grad

        if isinstance(upstream, Tensor):
            upstream = upstream.data

        if isinstance(upstream, (list, tuple)):
            raise ValueError("Loss gradient must be scalar.")

        scaled_gradient = [value * upstream for value in gradient]

        prediction._add_grad(Tensor(_unflatten(scaled_gradient, prediction.shape)))

    output._backward = _backward

    return output


def _softmax_and_log_probs(logits):
    """Calculate numerically stable softmax and log-softmax."""
    maximum = max(logits)
    shifted = [value - maximum for value in logits]

    exp_values = [math.exp(value) for value in shifted]
    denominator = sum(exp_values)

    probabilities = [value / denominator for value in exp_values]

    log_denominator = math.log(denominator)
    log_probs = [value - log_denominator for value in shifted]

    return probabilities, log_probs


class MSELoss(Module):
    """Mean Squared Error loss."""

    def forward(self, prediction, target):
        _validate_prediction(prediction)
        target_data = _validate_same_shape(prediction, target)

        predictions = _flatten(prediction.data)
        targets = _flatten(target_data)
        count = len(predictions)

        differences = [pred - actual for pred, actual in zip(predictions, targets)]

        loss = sum(value**2 for value in differences) / count

        gradient = [2.0 * value / count for value in differences]

        return _make_loss(prediction, loss, gradient)


class MAELoss(Module):
    """Mean Absolute Error (L1) loss."""

    def forward(self, prediction, target):
        _validate_prediction(prediction)
        target_data = _validate_same_shape(prediction, target)

        predictions = _flatten(prediction.data)
        targets = _flatten(target_data)
        count = len(predictions)

        differences = [pred - actual for pred, actual in zip(predictions, targets)]

        loss = sum(abs(value) for value in differences) / count

        # Subgradient at zero is defined as zero.
        gradient = [
            (1.0 if value > 0 else -1.0 if value < 0 else 0.0) / count
            for value in differences
        ]

        return _make_loss(prediction, loss, gradient)


class BCELoss(Module):
    """
    Binary Cross-Entropy loss.

    Expects probabilities between 0 and 1, not raw logits.
    """

    def __init__(self, eps=1e-7):
        super().__init__()

        if not isinstance(eps, Real) or isinstance(eps, bool) or not 0.0 < eps < 0.5:
            raise ValueError("eps must be a number between 0 and 0.5.")

        self.eps = float(eps)

    def forward(self, prediction, target):
        _validate_prediction(prediction)
        target_data = _validate_same_shape(prediction, target)

        predictions = _flatten(prediction.data)
        targets = _flatten(target_data)
        count = len(predictions)

        loss = 0.0
        gradient = []

        for pred, actual in zip(predictions, targets):
            if not 0.0 <= pred <= 1.0:
                raise ValueError("BCE predictions must be in [0, 1].")

            if not 0.0 <= actual <= 1.0:
                raise ValueError("BCE targets must be in [0, 1].")

            clipped = min(max(pred, self.eps), 1.0 - self.eps)

            loss -= actual * math.log(clipped) + (1.0 - actual) * math.log(
                1.0 - clipped
            )

            gradient.append((clipped - actual) / (clipped * (1.0 - clipped) * count))

        return _make_loss(prediction, loss / count, gradient)


class CrossEntropyLoss(Module):
    """
    Multiclass cross-entropy loss.
    Accepts raw logits and either:
    - Integer class indices: 2
    - One-hot / soft-label distributions: [0, 0, 1]

    Supports single samples (1D) and batches (2D).
    """

    def forward(self, prediction, target):
        _validate_prediction(prediction)

        if len(prediction.shape) not in (1, 2):
            raise ValueError("CrossEntropyLoss expects 1D or 2D logits.")

        logits = prediction.data
        target_data = _to_data(target)

        single_sample = len(prediction.shape) == 1
        samples = [logits] if single_sample else logits

        if single_sample:
            targets = [target_data]
        else:
            if not isinstance(target_data, (list, tuple)):
                raise TypeError("Batch targets must be a sequence.")
            targets = list(target_data)

        if len(samples) != len(targets):
            raise ValueError("Target count must match batch size.")

        num_classes = len(samples[0])

        if num_classes == 0:
            raise ValueError("Number of classes cannot be zero.")

        batch_size = len(samples)
        total_loss = 0.0
        all_gradients = []

        for sample, target_item in zip(samples, targets):
            if len(sample) != num_classes:
                raise ValueError("All samples must have equal class counts.")

            probabilities, log_probs = _softmax_and_log_probs(sample)

            # Integer class-index target.
            if isinstance(target_item, int) and not isinstance(target_item, bool):
                if not 0 <= target_item < num_classes:
                    raise ValueError("Class index is out of range.")

                target_distribution = [
                    1.0 if index == target_item else 0.0 for index in range(num_classes)
                ]

            # One-hot encoding or soft-label target.
            elif isinstance(target_item, (list, tuple)):
                if len(target_item) != num_classes:
                    raise ValueError("Target distribution must match class count.")

                target_distribution = list(target_item)

                if any(
                    not isinstance(value, Real)
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0.0
                    for value in target_distribution
                ):
                    raise ValueError(
                        "Target distributions must be finite and non-negative."
                    )

                if not math.isclose(
                    sum(target_distribution),
                    1.0,
                    rel_tol=1e-5,
                    abs_tol=1e-6,
                ):
                    raise ValueError("Each target distribution must sum to 1.")

            else:
                raise TypeError("Targets must be class indices or distributions.")

            total_loss -= sum(
                target_value * log_prob
                for target_value, log_prob in zip(target_distribution, log_probs)
            )

            gradient = [
                probability - target_value
                for probability, target_value in zip(probabilities, target_distribution)
            ]

            all_gradients.extend(gradient)

        loss = total_loss / batch_size

        gradients = [value / batch_size for value in all_gradients]

        return _make_loss(prediction, loss, gradients)


# Conventional name for MAE.
L1Loss = MAELoss


__all__ = [
    "MSELoss",
    "MAELoss",
    "L1Loss",
    "BCELoss",
    "CrossEntropyLoss",
]
