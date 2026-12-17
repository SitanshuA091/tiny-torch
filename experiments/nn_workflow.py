import random

from tqdm.auto import tqdm

from tinytorch.data import DataLoader, TensorDataset
from tinytorch.nn.activations import ReLU
from tinytorch.nn.containers import Sequential
from tinytorch.nn.layers import Linear
from tinytorch.nn.losses import MSELoss
from tinytorch.optim.sgd import SGD
from tinytorch.tensor import Tensor
from tinytorch.trainer import Trainer


def generate_data(n_samples=1000, seed=42):
    """Generate synthetic data for a simple regression problem."""
    rng = random.Random(seed)

    features = []
    targets = []

    for _ in range(n_samples):
        x1 = rng.uniform(-1, 1)
        x2 = rng.uniform(-1, 1)

        # Ground-truth function: y = 2*x1 - 3*x2 + 0.5
        y = 2 * x1 - 3 * x2 + 0.5

        features.append([x1, x2])
        targets.append([y])

    return features, targets


def main():
    random.seed(42)

    # 1. Generate synthetic dataset
    features, targets = generate_data()

    # 2. Train-validation split
    train_dataset = TensorDataset(
        Tensor(features[:800]),
        Tensor(targets[:800]),
    )

    val_dataset = TensorDataset(
        Tensor(features[800:]),
        Tensor(targets[800:]),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
    )

    # 3. Define a small MLP
    model = Sequential(
        Linear(2, 16),
        ReLU(),
        Linear(16, 1),
    )

    # 4. Loss and optimizer
    loss_fn = MSELoss()
    optimizer = SGD(model.parameters(), lr=0.03)

    # 5. Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
    )

    # 6. Training loop with progress bar
    epochs = 100

    progress = tqdm(range(epochs), desc="Training", unit="epoch")

    for epoch in progress:
        train_loss = trainer.train_epoch(train_loader)
        val_loss = trainer.evaluate(val_loader)

        progress.set_postfix(
            train_loss=f"{train_loss:.6f}",
            val_loss=f"{val_loss:.6f}",
        )

    print("\nTraining completed!")
    print(f"Final training loss:   {trainer.history['train_loss'][-1]:.6f}")
    print(f"Final validation loss: {trainer.history['val_loss'][-1]:.6f}")


if __name__ == "__main__":
    main()
