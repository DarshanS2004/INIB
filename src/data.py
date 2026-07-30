from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as functional
from sklearn.datasets import load_digits
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset, random_split
from torchvision import datasets, transforms

from src.config import CLASS_NAMES, DATA_DIR, SEED

DatasetName = Literal["MNIST", "Digits Demo"]


@dataclass(slots=True)
class DatasetBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_size: int
    val_size: int
    test_size: int
    image_shape: tuple[int, int]
    source: str


def _seeded_generator() -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return generator


def _mnist_transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor()])


def _load_digits_demo() -> tuple[TensorDataset, TensorDataset]:
    digits = load_digits()
    images = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16.0
    images = functional.interpolate(images, size=(28, 28), mode="bilinear", align_corners=False)
    labels = torch.tensor(digits.target, dtype=torch.long)

    split_index = int(len(images) * 0.8)
    train_dataset = TensorDataset(images[:split_index], labels[:split_index])
    test_dataset = TensorDataset(images[split_index:], labels[split_index:])
    return train_dataset, test_dataset


def load_base_datasets(dataset_name: DatasetName) -> tuple[Dataset, Dataset, str]:
    if dataset_name == "MNIST":
        train_dataset = datasets.MNIST(
            root=DATA_DIR,
            train=True,
            download=True,
            transform=_mnist_transform(),
        )
        test_dataset = datasets.MNIST(
            root=DATA_DIR,
            train=False,
            download=True,
            transform=_mnist_transform(),
        )
        source = "MNIST handwritten digits"
    else:
        train_dataset, test_dataset = _load_digits_demo()
        source = "sklearn digits demo dataset"

    return train_dataset, test_dataset, source


def create_dataloaders(
    dataset_name: DatasetName,
    batch_size: int = 128,
    validation_split: float = 0.1,
    subset_ratio: float = 1.0,
) -> DatasetBundle:
    train_dataset, test_dataset, source = load_base_datasets(dataset_name)

    if subset_ratio < 1.0:
        subset_length = max(256, int(len(train_dataset) * subset_ratio))
        indices = torch.randperm(len(train_dataset), generator=_seeded_generator())[:subset_length].tolist()
        train_dataset = Subset(train_dataset, indices)

    val_length = max(1, int(len(train_dataset) * validation_split))
    train_length = len(train_dataset) - val_length
    train_subset, val_subset = random_split(
        train_dataset,
        [train_length, val_length],
        generator=_seeded_generator(),
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return DatasetBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_size=len(train_subset),
        val_size=len(val_subset),
        test_size=len(test_dataset),
        image_shape=(28, 28),
        source=source,
    )


def get_preview_samples(dataset_name: DatasetName, count: int = 12) -> list[dict[str, np.ndarray | int]]:
    train_dataset, _, _ = load_base_datasets(dataset_name)
    preview_items: list[dict[str, np.ndarray | int]] = []

    for index in range(min(count, len(train_dataset))):
        image, label = train_dataset[index]
        if isinstance(image, torch.Tensor):
            array = image.squeeze(0).numpy()
        else:
            array = np.asarray(image, dtype=np.float32) / 255.0
        preview_items.append({"image": array, "label": int(label)})

    return preview_items


def get_class_distribution(dataset_name: DatasetName) -> dict[str, int]:
    train_dataset, _, _ = load_base_datasets(dataset_name)
    labels: list[int] = []

    for index in range(len(train_dataset)):
        _, label = train_dataset[index]
        labels.append(int(label))

    counter = Counter(labels)
    return {label: counter.get(int(label), 0) for label in CLASS_NAMES}


def dataset_facts(dataset_name: DatasetName) -> dict[str, str]:
    if dataset_name == "MNIST":
        return {
            "Source": "MNIST database",
            "Training Images": "60,000",
            "Test Images": "10,000",
            "Input Shape": "28 x 28 grayscale",
            "Classes": "Digits 0-9",
        }

    return {
        "Source": "sklearn.load_digits",
        "Training Images": "1,437",
        "Test Images": "360",
        "Input Shape": "28 x 28 upscaled",
        "Classes": "Digits 0-9",
    }

