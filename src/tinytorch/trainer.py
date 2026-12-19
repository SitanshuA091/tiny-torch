from numbers import Integral, Real

from tinytorch.tensor import Tensor


def _get_loss_value(loss):
    """Extract a scalar numeric value from a loss Tensor."""
    if not isinstance(loss, Tensor):
        raise TypeError("The loss function must return a Tensor.")

    if loss.shape != ():
        raise ValueError("The loss function must return a scalar Tensor.")

    if not isinstance(loss.data, Real) or isinstance(loss.data, bool):
        raise TypeError("The loss Tensor must contain a numeric scalar.")

    return float(loss.data)


class Trainer:
    """
    Coordinate model training, evaluation, and epoch management.
    Args: model, optimizer, loss_fn
    This Trainer expects loaders to yield (features, targets) pairs.
    """

    def __init__(self, model, optimizer, loss_fn):
        if not callable(model):
            raise TypeError("model must be callable.")

        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable.")

        if not callable(optimizer) and not callable(getattr(optimizer, "step", None)):
            raise TypeError("optimizer must provide a step() method.")

        if not callable(getattr(optimizer, "zero_grad", None)):
            raise TypeError("optimizer must provide a zero_grad() method.")

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn

        self.history = {
            "train_loss": [],
            "val_loss": [],
        }

    def train_epoch(self, train_loader):
        """
        Train the model for one epoch.
        Returns Average training loss across all samples.
        """
        self.model.train()

        total_loss = 0.0
        total_samples = 0

        for features, targets in train_loader:
            self.optimizer.zero_grad(set_to_none=True)

            predictions = self.model(features)
            loss = self.loss_fn(predictions, targets)

            loss_value = _get_loss_value(loss)
            batch_size = features.shape[0]

            if batch_size <= 0:
                raise ValueError("Training batches cannot be empty.")

            loss.backward()
            self.optimizer.step()

            total_loss += loss_value * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Cannot train on an empty dataset.")

        average_loss = total_loss / total_samples
        self.history["train_loss"].append(average_loss)

        return average_loss

    def evaluate(self, data_loader):
        """
        Evaluate the model without updating its parameters.
        Returns: Average evaluation loss across all samples.
        """
        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        for features, targets in data_loader:
            predictions = self.model(features)
            loss = self.loss_fn(predictions, targets)

            loss_value = _get_loss_value(loss)
            batch_size = features.shape[0]

            if batch_size <= 0:
                raise ValueError("Evaluation batches cannot be empty.")

            total_loss += loss_value * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Cannot evaluate on an empty dataset.")

        average_loss = total_loss / total_samples
        self.history["val_loss"].append(average_loss)

        return average_loss

    def fit(self, train_loader, epochs, val_loader=None):
        """
        Train the model for multiple epochs.
        Args: train_loader, epochs, val_loader
        Returns: Dict containing train and val loss history.
        """
        if not isinstance(epochs, Integral) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        for _ in range(epochs):
            self.train_epoch(train_loader)

            if val_loader is not None:
                self.evaluate(val_loader)

        return self.history


__all__ = ["Trainer"]
