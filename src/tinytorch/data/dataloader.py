import random
from copy import deepcopy
from numbers import Integral

from tinytorch.data.dataset import Dataset
from tinytorch.tensor import Tensor


def _collate_tensors(samples):
    """Stack individual Tensor samples into a batched Tensor."""
    if not all(isinstance(sample, Tensor) for sample in samples):
        raise TypeError("Dataset samples must contain Tensor objects.")

    expected_shape = samples[0].shape

    if any(sample.shape != expected_shape for sample in samples):
        raise ValueError("All samples in a batch must have matching shapes.")

    data = [deepcopy(sample.data) for sample in samples]

    return Tensor(data)


class DataLoader:
    """
    Iterable that generates mini-batches from a Dataset
    Each dataset sample must be a pair: (features, targets)
    """

    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
    ):
        if not isinstance(dataset, Dataset):
            raise TypeError("dataset must be an instance of Dataset.")

        if (
            not isinstance(batch_size, Integral)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean.")

        if not isinstance(drop_last, bool):
            raise TypeError("drop_last must be a boolean.")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        """Return the number of batches per iteration."""
        dataset_size = len(self.dataset)

        if self.drop_last:
            return dataset_size // self.batch_size

        return (dataset_size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """Yield mini-batches of features and targets."""
        indices = list(range(len(self.dataset)))

        if self.shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]

            if self.drop_last and len(batch_indices) < self.batch_size:
                break

            samples = [self.dataset[index] for index in batch_indices]

            if not all(
                isinstance(sample, (tuple, list)) and len(sample) == 2
                for sample in samples
            ):
                raise TypeError(
                    "Each dataset sample must be a pair of (features, targets)."
                )

            features = _collate_tensors([sample[0] for sample in samples])

            targets = _collate_tensors([sample[1] for sample in samples])

            yield features, targets


__all__ = ["DataLoader"]
