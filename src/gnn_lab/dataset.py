from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import OneHotDegree
from torch_geometric.utils import degree


def load_dataset(name: str, root: str = "data") -> TUDataset:
    dataset = TUDataset(root=root, name=name)
    if dataset.num_node_features == 0:
        max_degree = max(int(degree(d.edge_index[0], num_nodes=d.num_nodes).max()) for d in dataset)
        dataset = TUDataset(root=root, name=name, transform=OneHotDegree(max_degree))
    return dataset


def get_kfold_loaders(
    dataset: TUDataset,
    fold: int,
    k: int = 10,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    labels = np.array([int(d.y) for d in dataset])
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    splits = list(skf.split(np.arange(len(dataset)), labels))
    train_idx, test_idx = splits[fold]

    # Stratified val split from train. (Previous code took the first
    # val_ratio fraction of train_idx, which produced class-imbalanced
    # val sets because StratifiedKFold returns class-ordered indices.)
    train_idx, val_idx = train_test_split(
        train_idx,
        test_size=val_ratio,
        stratify=labels[train_idx],
        random_state=seed,
    )

    train_loader = DataLoader(dataset[train_idx.tolist()], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset[val_idx.tolist()], batch_size=batch_size)
    test_loader = DataLoader(dataset[test_idx.tolist()], batch_size=batch_size)
    return train_loader, val_loader, test_loader


def get_simple_loaders(
    dataset: TUDataset,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    torch.manual_seed(seed)
    dataset = dataset[torch.randperm(len(dataset))]
    n = len(dataset)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test
    train_loader = DataLoader(dataset[:n_train], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset[n_train : n_train + n_val], batch_size=batch_size)
    test_loader = DataLoader(dataset[n_train + n_val :], batch_size=batch_size)
    return train_loader, val_loader, test_loader
