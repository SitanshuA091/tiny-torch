import random
from abc import ABC, abstractmethod
from bisect import bisect_right
from copy import deepcopy
from numbers import Integral, Real

from tinytorch.tensor import Tensor


class Dataset(ABC):
    """Base class for map-style datasets."""

    @abstractmethod
    def __getitem__(self, index):
        """Return the sample at the given index."""
        raise NotImplementedError

    @abstractmethod
    def __len__(self):
        """Return the number of samples in the dataset."""
        raise NotImplementedError


class TensorDataset(Dataset):
    """
    Dataset wrapping multiple tensors.
    All tensors must have the same size along their first dimension.
    Corresponding elements are returned together as a tuple.
    """

    def __init__(self, *tensors):
        if not tensors:
            raise ValueError("TensorDataset requires at least one tensor.")

        for tensor in tensors:
            if not isinstance(tensor, Tensor):
                raise TypeError("All inputs must be Tensor instances.")

            if not tensor.shape:
                raise ValueError(
                    "TensorDataset requires tensors with at least one dimension."
                )

        sample_count = tensors[0].shape[0]

        if any(tensor.shape[0] != sample_count for tensor in tensors):
            raise ValueError(
                "All tensors must have the same size along the first dimension."
            )

        self.tensors = tensors
        self._length = sample_count

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer.")

        index = int(index)

        if index < 0:
            index += self._length

        if index < 0 or index >= self._length:
            raise IndexError("Dataset index out of range.")

        return tuple(
            Tensor(
                deepcopy(tensor.data[index]),
                requires_grad=tensor.requires_grad,
            )
            for tensor in self.tensors
        )


class Subset(Dataset):
    """
    Dataset representing a subset of another dataset.
    """

    def __init__(self, dataset, indices):
        if not isinstance(dataset, Dataset):
            raise TypeError("dataset must be an instance of Dataset.")

        self.dataset = dataset
        self.indices = list(indices)

        for index in self.indices:
            if (
                not isinstance(index, Integral)
                or isinstance(index, bool)
                or index < 0
                or index >= len(dataset)
            ):
                raise ValueError(f"Invalid dataset index: {index}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("Subset index must be an integer.")

        index = int(index)

        if index < 0:
            index += len(self.indices)

        if index < 0 or index >= len(self.indices):
            raise IndexError("Subset index out of range.")

        return self.dataset[self.indices[index]]


class ConcatDataset(Dataset):
    """
    Dataset formed by concatenating multiple datasets.)
    """

    def __init__(self, datasets):
        self.datasets = list(datasets)

        if not self.datasets:
            raise ValueError("ConcatDataset requires at least one dataset.")

        if any(not isinstance(ds, Dataset) for ds in self.datasets):
            raise TypeError("All entries must be Dataset instances.")

        self.cumulative_sizes = []
        total = 0

        for dataset in self.datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, index):
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer.")

        index = int(index)

        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range.")

        dataset_index = bisect_right(self.cumulative_sizes, index)

        previous_size = (
            self.cumulative_sizes[dataset_index - 1] if dataset_index > 0 else 0
        )

        return self.datasets[dataset_index][index - previous_size]


def random_split(dataset, lengths, generator=None):
    """
    Randomly split a dataset into non-overlapping subsets.
    lengths can contain:
    - Integers representing exact subset sizes.
    - Fractions between 0 and 1 that sum to 1.
    generator can be an integer seed, random.Random instance, or None.
    """
    if not isinstance(dataset, Dataset):
        raise TypeError("dataset must be an instance of Dataset.")

    lengths = list(lengths)

    if not lengths:
        raise ValueError("At least one split length is required.")

    if all(
        isinstance(length, Integral) and not isinstance(length, bool)
        for length in lengths
    ):
        if any(length < 0 for length in lengths):
            raise ValueError("Split lengths cannot be negative.")

        if sum(lengths) != len(dataset):
            raise ValueError("Integer split lengths must sum to the dataset size.")

    elif all(
        isinstance(length, Real) and not isinstance(length, bool) for length in lengths
    ):
        if any(length < 0 or length > 1 for length in lengths):
            raise ValueError("Split fractions must be between 0 and 1.")

        if not math_isclose(sum(lengths), 1.0):
            raise ValueError("Split fractions must sum to 1.")

        split_lengths = [int(length * len(dataset)) for length in lengths]

        remainder = len(dataset) - sum(split_lengths)

        for i in range(remainder):
            split_lengths[i % len(split_lengths)] += 1

        lengths = split_lengths

    else:
        raise TypeError("Split lengths must be either all integers or all fractions.")

    if isinstance(generator, random.Random):
        rng = generator
    else:
        rng = random.Random(generator)

    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    subsets = []
    offset = 0

    for length in lengths:
        subsets.append(Subset(dataset, indices[offset : offset + length]))
        offset += length

    return tuple(subsets)


def math_isclose(a, b):
    """Compare floating-point split fractions with a small tolerance."""
    return abs(a - b) <= 1e-9


__all__ = [
    "Dataset",
    "TensorDataset",
    "Subset",
    "ConcatDataset",
    "random_split",
]
