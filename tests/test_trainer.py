import pytest

from tinytorch.data import DataLoader, TensorDataset
from tinytorch.nn.losses import MSELoss
from tinytorch.nn.modules import Module
from tinytorch.optim.sgd import SGD
from tinytorch.tensor import Tensor
from tinytorch.trainer import Trainer


class ScaleModel(Module):
    """Simple trainable model: output = input * weight."""

    def __init__(self):
        super().__init__()
        self.weight = Tensor(0.0, requires_grad=True)

    def forward(self, x):
        return x * self.weight


@pytest.fixture
def train_loader():
    features = Tensor([1.0, 2.0, 3.0, 4.0])
    targets = Tensor([2.0, 4.0, 6.0, 8.0])

    dataset = TensorDataset(features, targets)

    return DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )


@pytest.fixture
def trainer():
    model = ScaleModel()
    optimizer = SGD(model.parameters(), lr=0.01)
    loss_fn = MSELoss()

    return Trainer(model, optimizer, loss_fn)


class TestTrainerInitialization:
    def test_initialization(self, trainer):
        assert isinstance(trainer.model, ScaleModel)
        assert isinstance(trainer.loss_fn, MSELoss)
        assert trainer.history == {
            "train_loss": [],
            "val_loss": [],
        }

    def test_rejects_invalid_model(self):
        with pytest.raises(TypeError):
            Trainer(None, SGD([], lr=0.01), MSELoss())

    def test_rejects_invalid_optimizer(self):
        with pytest.raises(TypeError):
            Trainer(ScaleModel(), object(), MSELoss())

    def test_rejects_invalid_loss_function(self):
        model = ScaleModel()
        optimizer = SGD(model.parameters(), lr=0.01)

        with pytest.raises(TypeError):
            Trainer(model, optimizer, None)


class TestTrainEpoch:
    def test_train_epoch_returns_loss(self, trainer, train_loader):
        loss = trainer.train_epoch(train_loader)

        assert isinstance(loss, float)
        assert loss >= 0.0

    def test_train_epoch_updates_parameters(self, trainer, train_loader):
        initial_weight = trainer.model.weight.data

        trainer.train_epoch(train_loader)

        assert trainer.model.weight.data != initial_weight

    def test_train_epoch_sets_training_mode(self, trainer, train_loader):
        trainer.model.eval()

        trainer.train_epoch(train_loader)

        assert trainer.model.training is True

    def test_train_epoch_records_history(self, trainer, train_loader):
        trainer.train_epoch(train_loader)

        assert len(trainer.history["train_loss"]) == 1

    def test_train_epoch_rejects_empty_loader(self, trainer):
        empty_dataset = TensorDataset(
            Tensor([]),
            Tensor([]),
        )
        loader = DataLoader(empty_dataset, batch_size=2)

        with pytest.raises(ValueError):
            trainer.train_epoch(loader)


class TestEvaluate:
    def test_evaluate_returns_loss(self, trainer, train_loader):
        loss = trainer.evaluate(train_loader)

        assert isinstance(loss, float)
        assert loss >= 0.0

    def test_evaluate_does_not_update_parameters(
        self,
        trainer,
        train_loader,
    ):
        initial_weight = trainer.model.weight.data

        trainer.evaluate(train_loader)

        assert trainer.model.weight.data == initial_weight

    def test_evaluate_sets_evaluation_mode(self, trainer, train_loader):
        trainer.model.train()

        trainer.evaluate(train_loader)

        assert trainer.model.training is False

    def test_evaluate_records_history(self, trainer, train_loader):
        trainer.evaluate(train_loader)

        assert len(trainer.history["val_loss"]) == 1

    def test_evaluate_rejects_empty_loader(self, trainer):
        empty_dataset = TensorDataset(
            Tensor([]),
            Tensor([]),
        )
        loader = DataLoader(empty_dataset, batch_size=2)

        with pytest.raises(ValueError):
            trainer.evaluate(loader)


class TestFit:
    def test_fit_runs_multiple_epochs(self, trainer, train_loader):
        history = trainer.fit(train_loader, epochs=3)

        assert len(history["train_loss"]) == 3
        assert len(history["val_loss"]) == 0

    def test_fit_with_validation(self, trainer, train_loader):
        history = trainer.fit(
            train_loader,
            epochs=3,
            val_loader=train_loader,
        )

        assert len(history["train_loss"]) == 3
        assert len(history["val_loss"]) == 3

    def test_fit_reduces_loss(self, trainer, train_loader):
        history = trainer.fit(train_loader, epochs=10)

        assert history["train_loss"][-1] < history["train_loss"][0]

    @pytest.mark.parametrize("epochs", [0, -1, 1.5, True])
    def test_fit_rejects_invalid_epochs(
        self,
        trainer,
        train_loader,
        epochs,
    ):
        with pytest.raises(ValueError):
            trainer.fit(train_loader, epochs=epochs)

    def test_fit_returns_training_history(self, trainer, train_loader):
        history = trainer.fit(train_loader, epochs=2)

        assert isinstance(history, dict)
        assert "train_loss" in history
        assert "val_loss" in history
