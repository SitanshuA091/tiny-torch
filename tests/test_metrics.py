import pytest

from tinytorch.nn.metrics import (
    Accuracy,
    F1Score,
    MeanAbsoluteError,
    MeanSquaredError,
    Precision,
    Recall,
)
from tinytorch.tensor import Tensor


class TestAccuracy:
    def test_binary_accuracy(self):
        predictions = [0.9, 0.2, 0.8, 0.4]
        targets = [1, 0, 1, 1]

        assert Accuracy()(predictions, targets) == pytest.approx(0.75)

    def test_perfect_accuracy(self):
        predictions = [0.9, 0.1, 0.8]
        targets = [1, 0, 1]

        assert Accuracy()(predictions, targets) == 1.0

    def test_multiclass_accuracy(self):
        predictions = [
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
            [0.2, 0.3, 0.5],
            [0.6, 0.2, 0.2],
        ]
        targets = [0, 1, 2, 1]

        assert Accuracy()(predictions, targets) == 0.75


class TestPrecision:
    def test_binary_precision(self):
        predictions = [0.9, 0.2, 0.8, 0.4]
        targets = [1, 0, 1, 1]

        assert Precision()(predictions, targets) == 1.0

    def test_precision_with_false_positives(self):
        predictions = [0.9, 0.8, 0.2, 0.1]
        targets = [1, 0, 1, 0]

        assert Precision()(predictions, targets) == 0.5

    def test_macro_precision(self):
        predictions = [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.2, 0.8],
        ]
        targets = [0, 1, 1, 1]

        assert Precision(average="macro")(predictions, targets) == pytest.approx(0.75)

    def test_micro_precision(self):
        predictions = [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.2, 0.8],
        ]
        targets = [0, 1, 1, 1]

        assert Precision(average="micro")(predictions, targets) == pytest.approx(0.75)


class TestRecall:
    def test_binary_recall(self):
        predictions = [0.9, 0.2, 0.8, 0.4]
        targets = [1, 0, 1, 1]

        assert Recall()(predictions, targets) == pytest.approx(2 / 3)

    def test_recall_with_false_negatives(self):
        predictions = [0.9, 0.2, 0.8, 0.4]
        targets = [1, 0, 1, 0]

        assert Recall()(predictions, targets) == 1.0

    def test_macro_recall(self):
        predictions = [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.2, 0.8],
        ]
        targets = [0, 1, 1, 1]
        assert Recall(average="macro")(predictions, targets) == pytest.approx(5 / 6)


class TestF1Score:
    def test_binary_f1(self):
        predictions = [0.9, 0.2, 0.8, 0.4]
        targets = [1, 0, 1, 1]

        assert F1Score()(predictions, targets) == pytest.approx(0.8)

    def test_f1_with_no_true_positives(self):
        predictions = [0.1, 0.2, 0.3]
        targets = [1, 1, 1]

        assert F1Score()(predictions, targets) == 0.0

    def test_macro_f1(self):
        predictions = [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.2, 0.8],
        ]
        targets = [0, 1, 1, 1]
        assert F1Score(average="macro")(predictions, targets) == pytest.approx(11 / 15)


class TestRegressionMetrics:
    def test_mean_squared_error(self):
        predictions = [2.0, 3.0, 4.0]
        targets = [1.0, 2.0, 2.0]

        assert MeanSquaredError()(predictions, targets) == pytest.approx(2.0)

    def test_mean_absolute_error(self):
        predictions = [2.0, 3.0, 4.0]
        targets = [1.0, 2.0, 2.0]

        assert MeanAbsoluteError()(predictions, targets) == pytest.approx(4 / 3)

    def test_zero_regression_error(self):
        predictions = [1.0, 2.0, 3.0]

        assert MeanSquaredError()(predictions, predictions) == 0.0
        assert MeanAbsoluteError()(predictions, predictions) == 0.0

    def test_regression_with_nested_data(self):
        predictions = [[1.0, 2.0], [3.0, 4.0]]
        targets = [[2.0, 2.0], [2.0, 5.0]]

        assert MeanSquaredError()(predictions, targets) == pytest.approx(0.75)

        assert MeanAbsoluteError()(predictions, targets) == pytest.approx(0.75)


class TestMetricDataTypes:
    def test_all_metrics_accept_python_and_tensor_inputs(self):
        binary_predictions = [0.9, 0.2, 0.8, 0.4]
        binary_targets = [1, 0, 1, 1]

        regression_predictions = [2, 3, 4]
        regression_targets = [1, 2, 2]

        metrics = [
            (Accuracy(), binary_predictions, binary_targets),
            (Precision(), binary_predictions, binary_targets),
            (Recall(), binary_predictions, binary_targets),
            (F1Score(), binary_predictions, binary_targets),
            (
                MeanSquaredError(),
                regression_predictions,
                regression_targets,
            ),
            (
                MeanAbsoluteError(),
                regression_predictions,
                regression_targets,
            ),
        ]

        for metric, predictions, targets in metrics:
            python_result = metric(predictions, targets)

            tensor_result = metric(
                Tensor(predictions),
                Tensor(targets),
            )

            assert isinstance(python_result, float)
            assert isinstance(tensor_result, float)
            assert tensor_result == pytest.approx(python_result)


class TestMetricValidation:
    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError):
            Accuracy()([0.9, 0.2], [1])

    def test_rejects_empty_inputs(self):
        with pytest.raises(ValueError):
            MeanSquaredError()([], [])

    def test_rejects_non_numeric_values(self):
        with pytest.raises(TypeError):
            MeanAbsoluteError()([1.0, "invalid"], [1.0, 2.0])

    def test_rejects_boolean_values(self):
        with pytest.raises(TypeError):
            MeanSquaredError()([True, False], [1, 0])

    def test_rejects_invalid_binary_targets(self):
        with pytest.raises(ValueError):
            Accuracy()([0.2, 0.8], [0, 2])

    def test_rejects_invalid_binary_probabilities(self):
        with pytest.raises(ValueError):
            Accuracy()([0.2, 1.5], [0, 1])

    def test_rejects_invalid_average(self):
        with pytest.raises(ValueError):
            Precision(average="weighted")

    def test_rejects_multiclass_with_binary_average(self):
        predictions = [
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
        ]
        targets = [0, 1]

        # Binary averaging is only valid for binary class labels.
        # Use a third class to verify multiclass rejection.
        predictions.append([0.1, 0.2, 0.7])
        targets.append(2)

        with pytest.raises(ValueError):
            Precision()(predictions, targets)

    def test_custom_binary_threshold(self):
        predictions = [0.6, 0.4, 0.7]
        targets = [1, 0, 0]
        assert Accuracy(threshold=0.5)(predictions, targets) == pytest.approx(2 / 3)

        assert Accuracy(threshold=0.65)(predictions, targets) == pytest.approx(1 / 3)

    def test_zero_division_returns_zero(self):
        predictions = [0.1, 0.2, 0.3]
        targets = [0, 0, 0]

        assert Precision()(predictions, targets) == 0.0
        assert Recall()(predictions, targets) == 0.0
        assert F1Score()(predictions, targets) == 0.0
