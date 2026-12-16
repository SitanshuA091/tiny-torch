from numbers import Real

from tinytorch.tensor import Tensor


def _to_data(value):
    """Extract data from a Tensor or accept a Python sequence."""
    if isinstance(value, Tensor):
        return value.data

    return value


def _is_sequence(value):
    return isinstance(value, (list, tuple))


def _flatten(value):
    """Flatten nested numeric data into a one-dimensional list."""
    if _is_sequence(value):
        result = []

        for item in value:
            result.extend(_flatten(item))

        return result

    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError("Metric inputs must contain numeric values.")

    return [float(value)]


def _shape(value):
    """Determine the shape of nested list or tuple data."""
    if not _is_sequence(value):
        return ()

    if not value:
        return (0,)

    child_shape = _shape(value[0])

    if any(_shape(item) != child_shape for item in value):
        raise ValueError("Metric inputs must have consistent dimensions.")

    return (len(value),) + child_shape


def _numeric_inputs(predictions, targets):
    """Validate and flatten prediction and target values."""
    predictions = _to_data(predictions)
    targets = _to_data(targets)

    prediction_shape = _shape(predictions)
    target_shape = _shape(targets)

    if prediction_shape != target_shape:
        raise ValueError("Predictions and targets must have matching shapes.")

    prediction_values = _flatten(predictions)
    target_values = _flatten(targets)

    if not prediction_values:
        raise ValueError("Metric inputs cannot be empty.")

    return prediction_values, target_values


def _classification_inputs(predictions, targets, threshold):
    """Convert binary or multiclass predictions into class labels."""
    predictions = _to_data(predictions)
    targets = _to_data(targets)

    prediction_shape = _shape(predictions)
    target_shape = _shape(targets)

    if len(target_shape) != 1:
        raise ValueError("Targets must contain one class label per sample.")

    if len(prediction_shape) not in (1, 2):
        raise ValueError("Predictions must be 1D binary values or 2D class scores.")

    if prediction_shape[0] != target_shape[0]:
        raise ValueError(
            "Predictions and targets must contain the same number of samples."
        )

    target_values = _flatten(targets)

    if not target_values:
        raise ValueError("Metric inputs cannot be empty.")

    if len(prediction_shape) == 1:
        prediction_values = _flatten(predictions)

        if any(value not in (0.0, 1.0) for value in target_values):
            raise ValueError("Binary targets must contain only 0 and 1.")

        if any(value < 0.0 or value > 1.0 for value in prediction_values):
            raise ValueError(
                "Binary predictions must be probabilities between 0 and 1."
            )

        predicted_labels = [int(value >= threshold) for value in prediction_values]

        actual_labels = [int(value) for value in target_values]

    else:
        class_count = prediction_shape[1]

        if class_count < 2:
            raise ValueError("Multiclass predictions need at least two classes.")

        rows = predictions

        if any(not _is_sequence(row) or len(row) != class_count for row in rows):
            raise ValueError("Invalid multiclass prediction dimensions.")

        predicted_labels = []

        for row in rows:
            scores = _flatten(row)
            predicted_labels.append(max(range(class_count), key=scores.__getitem__))

        if any(
            not value.is_integer() or value < 0 or value >= class_count
            for value in target_values
        ):
            raise ValueError("Targets contain invalid class indices.")

        actual_labels = [int(value) for value in target_values]

    return predicted_labels, actual_labels


class Accuracy:
    """Calculate the fraction of correctly classified samples."""

    def __init__(self, threshold=0.5):
        if (
            not isinstance(threshold, Real)
            or isinstance(threshold, bool)
            or not 0 <= threshold <= 1
        ):
            raise ValueError("threshold must be between 0 and 1.")

        self.threshold = float(threshold)

    def __call__(self, predictions, targets):
        predicted, actual = _classification_inputs(
            predictions, targets, threshold=self.threshold
        )

        correct = sum(p == t for p, t in zip(predicted, actual))

        return correct / len(actual)


class _ClassificationMetric:
    """Base class for precision, recall, and F1 score."""

    def __init__(
        self,
        average="binary",
        pos_label=1,
        threshold=0.5,
    ):
        if average not in ("binary", "macro", "micro"):
            raise ValueError("average must be 'binary', 'macro', or 'micro'.")

        if (
            not isinstance(threshold, Real)
            or isinstance(threshold, bool)
            or not 0 <= threshold <= 1
        ):
            raise ValueError("threshold must be between 0 and 1.")

        self.average = average
        self.pos_label = pos_label
        self.threshold = float(threshold)

    def _calculate(self, tp, fp, fn):
        raise NotImplementedError

    def __call__(self, predictions, targets):
        predicted, actual = _classification_inputs(predictions, targets, self.threshold)

        classes = sorted(set(actual) | set(predicted))

        if self.average == "binary":
            if any(label not in (0, 1) for label in classes):
                raise ValueError("Binary averaging requires binary class labels.")

            if self.pos_label not in (0, 1):
                raise ValueError("pos_label must be 0 or 1.")

            labels = [self.pos_label]

        elif self.average == "macro":
            labels = classes

        else:
            tp = sum(p == t for p, t in zip(predicted, actual))
            fp = sum(p != t for p, t in zip(predicted, actual))
            fn = fp

            return self._calculate(tp, fp, fn)

        scores = []

        for label in labels:
            tp = sum(p == label and t == label for p, t in zip(predicted, actual))
            fp = sum(p == label and t != label for p, t in zip(predicted, actual))
            fn = sum(p != label and t == label for p, t in zip(predicted, actual))

            scores.append(self._calculate(tp, fp, fn))

        return sum(scores) / len(scores)


class Precision(_ClassificationMetric):
    """Calculate binary or multiclass precision."""

    def _calculate(self, tp, fp, fn):
        denominator = tp + fp
        return tp / denominator if denominator else 0.0


class Recall(_ClassificationMetric):
    """Calculate binary or multiclass recall."""

    def _calculate(self, tp, fp, fn):
        denominator = tp + fn
        return tp / denominator if denominator else 0.0


class F1Score(_ClassificationMetric):
    """Calculate binary or multiclass F1 score."""

    def _calculate(self, tp, fp, fn):
        denominator = 2 * tp + fp + fn
        return 2 * tp / denominator if denominator else 0.0


class MeanSquaredError:
    """Calculate mean squared error for regression predictions."""

    def __call__(self, predictions, targets):
        predicted, actual = _numeric_inputs(predictions, targets)

        return sum((p - t) ** 2 for p, t in zip(predicted, actual)) / len(actual)


class MeanAbsoluteError:
    """Calculate mean absolute error for regression predictions."""

    def __call__(self, predictions, targets):
        predicted, actual = _numeric_inputs(predictions, targets)

        return sum(abs(p - t) for p, t in zip(predicted, actual)) / len(actual)


__all__ = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1Score",
    "MeanSquaredError",
    "MeanAbsoluteError",
]
