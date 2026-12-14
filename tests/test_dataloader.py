import pytest

from tinytorch.data import DataLoader, Dataset, Subset, TensorDataset
from tinytorch.tensor import Tensor


@pytest.fixture
def dataset():
    features = Tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0],
        ]
    )

    targets = Tensor([0, 1, 0, 1, 0])

    return TensorDataset(features, targets)


class CustomDataset(Dataset):
    """Dataset used to test custom sample behavior."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class TestDataLoaderInitialization:
    def test_default_arguments(self, dataset):
        loader = DataLoader(dataset)

        assert loader.dataset is dataset
        assert loader.batch_size == 1
        assert loader.shuffle is False
        assert loader.drop_last is False

    def test_custom_arguments(self, dataset):
        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            drop_last=True,
        )

        assert loader.batch_size == 4
        assert loader.shuffle is True
        assert loader.drop_last is True

    def test_rejects_invalid_dataset(self):
        with pytest.raises(TypeError):
            DataLoader([1, 2, 3])

    @pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
    def test_rejects_invalid_batch_size(self, dataset, batch_size):
        with pytest.raises(ValueError):
            DataLoader(dataset, batch_size=batch_size)

    @pytest.mark.parametrize("shuffle", [1, "true", None])
    def test_rejects_invalid_shuffle(self, dataset, shuffle):
        with pytest.raises(TypeError):
            DataLoader(dataset, shuffle=shuffle)

    @pytest.mark.parametrize("drop_last", [1, "true", None])
    def test_rejects_invalid_drop_last(self, dataset, drop_last):
        with pytest.raises(TypeError):
            DataLoader(dataset, drop_last=drop_last)


class TestDataLoaderBatching:
    def test_batch_size_one(self, dataset):
        loader = DataLoader(dataset, batch_size=1)

        features, targets = next(iter(loader))

        assert features.shape == (1, 2)
        assert targets.shape == (1,)
        assert features.data == [[1.0, 2.0]]
        assert targets.data == [0]

    def test_batch_size_multiple(self, dataset):
        loader = DataLoader(dataset, batch_size=2)

        features, targets = next(iter(loader))

        assert features.shape == (2, 2)
        assert targets.shape == (2,)
        assert features.data == [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
        assert targets.data == [0, 1]

    def test_returns_feature_target_pairs(self, dataset):
        loader = DataLoader(dataset, batch_size=2)

        for features, targets in loader:
            assert isinstance(features, Tensor)
            assert isinstance(targets, Tensor)

    def test_returns_all_batches(self, dataset):
        loader = DataLoader(dataset, batch_size=2)

        batches = list(loader)

        assert len(batches) == 3
        assert batches[0][1].data == [0, 1]
        assert batches[1][1].data == [0, 1]
        assert batches[2][1].data == [0]

    def test_batch_size_larger_than_dataset(self, dataset):
        loader = DataLoader(dataset, batch_size=10)

        batches = list(loader)

        assert len(batches) == 1
        assert batches[0][0].shape == (5, 2)
        assert batches[0][1].shape == (5,)

    def test_does_not_modify_original_dataset(self, dataset):
        original_features = [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0],
        ]

        loader = DataLoader(dataset, batch_size=2)
        list(loader)

        assert dataset.tensors[0].data == original_features


class TestDataLoaderShuffle:
    def test_shuffle_false_preserves_order(self, dataset):
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        batches = list(loader)

        assert batches[0][1].data == [0, 1]
        assert batches[1][1].data == [0, 1]
        assert batches[2][1].data == [0]

    def test_shuffle_true_shuffles_indices(self, dataset, monkeypatch):
        def reverse_indices(indices):
            indices.reverse()

        monkeypatch.setattr(
            "tinytorch.data.dataloader.random.shuffle",
            reverse_indices,
        )

        loader = DataLoader(dataset, batch_size=2, shuffle=True)
        batches = list(loader)

        assert batches[0][1].data == [0, 1]
        assert batches[0][0].data == [
            [9.0, 10.0],
            [7.0, 8.0],
        ]


class TestDataLoaderDropLast:
    def test_drop_last_false(self, dataset):
        loader = DataLoader(
            dataset,
            batch_size=2,
            drop_last=False,
        )

        batches = list(loader)

        assert len(batches) == 3
        assert batches[-1][0].shape == (1, 2)

    def test_drop_last_true(self, dataset):
        loader = DataLoader(
            dataset,
            batch_size=2,
            drop_last=True,
        )

        batches = list(loader)

        assert len(batches) == 2
        assert all(features.shape[0] == 2 for features, _ in batches)

    def test_drop_last_with_exact_batches(self):
        dataset = TensorDataset(
            Tensor([[1], [2], [3], [4]]),
            Tensor([0, 1, 0, 1]),
        )

        loader = DataLoader(dataset, batch_size=2, drop_last=True)

        assert len(list(loader)) == 2


class TestDataLoaderLength:
    @pytest.mark.parametrize(
        ("size", "batch_size", "drop_last", "expected"),
        [
            (5, 2, False, 3),
            (5, 2, True, 2),
            (4, 2, False, 2),
            (4, 2, True, 2),
            (5, 10, False, 1),
            (5, 10, True, 0),
            (0, 2, False, 0),
        ],
    )
    def test_loader_length(
        self,
        size,
        batch_size,
        drop_last,
        expected,
    ):
        features = Tensor([[float(i)] for i in range(size)])
        targets = Tensor([i for i in range(size)])

        dataset = TensorDataset(features, targets)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            drop_last=drop_last,
        )

        assert len(loader) == expected
        assert len(list(loader)) == expected


class TestDataLoaderCompatibility:
    def test_with_subset(self, dataset):
        subset = Subset(dataset, [0, 2, 4])

        loader = DataLoader(subset, batch_size=2)

        batches = list(loader)

        assert len(batches) == 2
        assert batches[0][0].data == [
            [1.0, 2.0],
            [5.0, 6.0],
        ]
        assert batches[0][1].data == [0, 0]

    def test_with_custom_dataset(self):
        samples = [
            (Tensor([1.0, 2.0]), Tensor(0)),
            (Tensor([3.0, 4.0]), Tensor(1)),
        ]

        dataset = CustomDataset(samples)
        loader = DataLoader(dataset, batch_size=2)

        features, targets = next(iter(loader))

        assert features.data == [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
        assert targets.data == [0, 1]

    def test_rejects_invalid_sample_structure(self):
        dataset = CustomDataset([Tensor([1.0, 2.0])])
        loader = DataLoader(dataset)

        with pytest.raises(TypeError):
            next(iter(loader))

    def test_rejects_mismatched_feature_shapes(self):
        dataset = CustomDataset(
            [
                (Tensor([1.0, 2.0]), Tensor(0)),
                (Tensor([3.0]), Tensor(1)),
            ]
        )

        loader = DataLoader(dataset, batch_size=2)

        with pytest.raises(ValueError):
            next(iter(loader))

    def test_rejects_non_tensor_samples(self):
        dataset = CustomDataset(
            [
                ([1.0, 2.0], 0),
                ([3.0, 4.0], 1),
            ]
        )

        loader = DataLoader(dataset, batch_size=2)

        with pytest.raises(TypeError):
            next(iter(loader))
