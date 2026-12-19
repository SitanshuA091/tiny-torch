import random

from tqdm.auto import tqdm

from tinytorch.data import DataLoader, TensorDataset
from tinytorch.nn.activations import ReLU, Sigmoid
from tinytorch.nn.containers import Sequential
from tinytorch.nn.layers import Linear
from tinytorch.nn.losses import BCELoss
from tinytorch.nn.metrics import Accuracy
from tinytorch.optim.adam import Adam
from tinytorch.tensor import Tensor
from tinytorch.trainer import Trainer


def generate_data(n_samples=1000, seed=42):
    """
    Generate an XNOR style binary classification dataset.
    Class 1: Both features have the same sign.
    Class 0: Features have opposite signs.
    """
    rng = random.Random(seed)

    features = []
    targets = []

    for _ in range(n_samples):
        x1 = rng.uniform(-1, 1)
        x2 = rng.uniform(-1, 1)

        label = float((x1 >= 0) == (x2 >= 0))

        features.append([x1, x2])
        targets.append([label])

    return features, targets


def main():
    random.seed(42)

    # 1. Generate data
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
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
    )

    # 3. Define the classification network
    model = Sequential(
        Linear(2, 16),
        ReLU(),
        Linear(16, 8),
        ReLU(),
        Linear(8, 1),
        Sigmoid(),
    )

    # 4. Loss and optimizer
    loss_fn = BCELoss()
    optimizer = Adam(model.parameters(), lr=0.01)

    # 5. Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
    )

    accuracy_metric = Accuracy()

    # 6. Train
    epochs = 100

    progress = tqdm(range(epochs), desc="XNOR Training", unit="epoch")

    for epoch in progress:
        train_loss = trainer.train_epoch(train_loader)
        val_loss = trainer.evaluate(val_loader)

        progress.set_postfix(
            train_loss=f"{train_loss:.5f}",
            val_loss=f"{val_loss:.5f}",
        )

    # 7. Evaluate classification accuracy
    model.eval()

    predictions = model(Tensor(features[800:]))

    # Convert (N, 1) outputs into a 1D probability list.
    predicted_probabilities = [row[0] for row in predictions.data]

    actual_labels = [row[0] for row in targets[800:]]

    accuracy = accuracy_metric(
        predicted_probabilities,
        actual_labels,
    )

    print("\nTraining completed!")
    print(f"Final training loss: {trainer.history['train_loss'][-1]:.6f}")
    print(f"Final validation loss: {trainer.history['val_loss'][-1]:.6f}")
    print(f"Validation accuracy: {accuracy:.2%}")

    # 8. Inspect a few predictions
    print("\nSample predictions:")

    for i in range(10):
        probability = predicted_probabilities[i]
        predicted_class = int(probability >= 0.5)
        actual_class = int(actual_labels[i])

        print(
            f"Input: {features[800 + i]} | "
            f"Probability: {probability:.4f} | "
            f"Predicted: {predicted_class} | "
            f"Actual: {actual_class}"
        )


if __name__ == "__main__":
    main()
