import pytest

from tinytorch.data import ConcatDataset, Dataset, Subset, TensorDataset, random_split
from tinytorch.tensor import Tensor


class ListDataset(Dataset):
    """Simple custom dataset for testing."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class TestTensorDataset:
    def test_creation(self):
        features = Tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = Tensor([0, 1])

        dataset = TensorDataset(features, labels)

        assert len(dataset) == 2

    def test_single_tensor(self):
        tensor = Tensor([[1.0, 2.0], [3.0, 4.0]])
        dataset = TensorDataset(tensor)

        assert len(dataset) == 2
        assert dataset[0][0].data == [1.0, 2.0]

    def test_sample_retrieval(self):
        features = Tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = Tensor([0, 1])

        dataset = TensorDataset(features, labels)

        x, y = dataset[0]

        assert x.data == [1.0, 2.0]
        assert y.data == 0

    def test_negative_indexing(self):
        dataset = TensorDataset(Tensor([[1, 2], [3, 4]]))

        assert dataset[-1][0].data == [3, 4]

    def test_out_of_range(self):
        dataset = TensorDataset(Tensor([[1, 2], [3, 4]]))

        with pytest.raises(IndexError):
            dataset[2]

    def test_invalid_index(self):
        dataset = TensorDataset(Tensor([[1, 2], [3, 4]]))

        with pytest.raises(TypeError):
            dataset[1.5]

    def test_requires_at_least_one_tensor(self):
        with pytest.raises(ValueError):
            TensorDataset()

    def test_rejects_non_tensor(self):
        with pytest.raises(TypeError):
            TensorDataset([[1, 2], [3, 4]])

    def test_rejects_scalar_tensor(self):
        with pytest.raises(ValueError):
            TensorDataset(Tensor(5.0))

    def test_rejects_mismatched_lengths(self):
        features = Tensor([[1, 2], [3, 4]])
        labels = Tensor([0, 1, 2])

        with pytest.raises(ValueError):
            TensorDataset(features, labels)


class TestSubset:
    def test_subset_creation(self):
        dataset = ListDataset([10, 20, 30, 40])
        subset = Subset(dataset, [0, 2])

        assert len(subset) == 2
        assert subset[0] == 10
        assert subset[1] == 30

    def test_negative_indexing(self):
        dataset = ListDataset([10, 20, 30])
        subset = Subset(dataset, [0, 2])

        assert subset[-1] == 30

    def test_invalid_index(self):
        dataset = ListDataset([10, 20, 30])

        with pytest.raises(ValueError):
            Subset(dataset, [5])

    def test_out_of_range(self):
        subset = Subset(ListDataset([10, 20]), [0])

        with pytest.raises(IndexError):
            subset[1]


class TestConcatDataset:
    def test_concatenation(self):
        first = ListDataset([1, 2])
        second = ListDataset([3, 4])

        dataset = ConcatDataset([first, second])

        assert len(dataset) == 4
        assert dataset[0] == 1
        assert dataset[2] == 3
        assert dataset[3] == 4

    def test_negative_indexing(self):
        dataset = ConcatDataset(
            [
                ListDataset([1, 2]),
                ListDataset([3, 4]),
            ]
        )

        assert dataset[-1] == 4

    def test_out_of_range(self):
        dataset = ConcatDataset([ListDataset([1, 2])])

        with pytest.raises(IndexError):
            dataset[2]

    def test_empty_dataset_combination(self):
        dataset = ConcatDataset(
            [
                ListDataset([]),
                ListDataset([1, 2]),
            ]
        )

        assert len(dataset) == 2
        assert dataset[0] == 1


class TestRandomSplit:
    def test_integer_split(self):
        dataset = ListDataset(list(range(10)))

        train, validation = random_split(
            dataset,
            [8, 2],
            generator=42,
        )

        assert len(train) == 8
        assert len(validation) == 2

    def test_fractional_split(self):
        dataset = ListDataset(list(range(100)))

        train, validation = random_split(
            dataset,
            [0.8, 0.2],
            generator=42,
        )

        assert len(train) == 80
        assert len(validation) == 20

    def test_reproducibility(self):
        dataset = ListDataset(list(range(10)))

        first = random_split(dataset, [8, 2], generator=42)
        second = random_split(dataset, [8, 2], generator=42)

        assert [first[0][i] for i in range(8)] == [second[0][i] for i in range(8)]

    def test_no_overlap(self):
        dataset = ListDataset(list(range(10)))

        train, validation = random_split(
            dataset,
            [8, 2],
            generator=42,
        )

        train_values = {train[i] for i in range(len(train))}
        validation_values = {validation[i] for i in range(len(validation))}

        assert train_values.isdisjoint(validation_values)

    def test_invalid_split_lengths(self):
        dataset = ListDataset(list(range(10)))

        with pytest.raises(ValueError):
            random_split(dataset, [5, 2])

    def test_invalid_fractions(self):
        dataset = ListDataset(list(range(10)))

        with pytest.raises(ValueError):
            random_split(dataset, [0.5, 0.3])
