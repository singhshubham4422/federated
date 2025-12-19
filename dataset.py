from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    num_classes = labels.max() + 1
    class_indices = [np.where(labels == y)[0] for y in range(num_classes)]
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = class_indices[c]
        proportions = rng.dirichlet(alpha=[alpha] * num_clients)
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)
        shards = np.split(idx_c, splits[:-1])
        for i, shard in enumerate(shards):
            client_indices[i].extend(shard.tolist())
    return [np.array(sorted(idx)) for idx in client_indices]


def get_mnist_loaders(
    num_clients: int,
    batch_size: int,
    alpha: float = 0.5,
    seed: int = 42,
    data_dir: str = "./data",
) -> Tuple[List[DataLoader], DataLoader]:
    set_seed(seed)
    transform = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    partitions = _dirichlet_partition(train.targets.numpy(), num_clients, alpha, seed)
    client_loaders: List[DataLoader] = []
    for idx in partitions:
        subset: Dataset[int] = Subset(train, idx.tolist())
        client_loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=0))
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    return client_loaders, test_loader
