from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch_geometric.datasets import ZINC, MoleculeNet, TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import OneHotDegree
from torch_geometric.utils import degree


def load_cls(name: str, root: str = "data") -> TUDataset:
    """Load a TU classification dataset. Adds OneHotDegree for featureless ones."""
    dataset = TUDataset(root=root, name=name)
    if dataset.num_node_features == 0:
        max_degree = max(
            int(degree(d.edge_index[0], num_nodes=d.num_nodes).max()) for d in dataset
        )
        dataset.transform = OneHotDegree(max_degree)
    return dataset


def load_reg(name: str, root: str = "data", seed: int = 42) -> tuple:
    """Load a regression dataset. Returns (train, val, test) splits."""
    name = name.lower()
    if name == "zinc":
        sub = f"{root}/zinc"
        return (
            ZINC(root=sub, subset=True, split="train"),
            ZINC(root=sub, subset=True, split="val"),
            ZINC(root=sub, subset=True, split="test"),
        )
    if name == "esol":
        full = MoleculeNet(root=f"{root}/esol", name="ESOL")
        return _split(full, seed=seed)
    raise ValueError(f"Unknown regression dataset: {name!r}. Supported: zinc, esol")


def _split(dataset, seed: int) -> tuple:
    """80/10/10 random split for datasets without predefined splits."""
    n = len(dataset)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    return (
        dataset[idx[:n_train]],
        dataset[idx[n_train : n_train + n_val]],
        dataset[idx[n_train + n_val :]],
    )


def get_kfold_loaders(
    dataset: TUDataset,
    fold: int,
    k: int = 10,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    labels = np.array([int(d.y) for d in dataset])
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    splits = list(skf.split(np.arange(len(dataset)), labels))
    train_idx, test_idx = splits[fold]

    # taking the first fraction of train_idx without stratification produces
    # class-imbalanced val sets because StratifiedKFold returns class-ordered indices
    train_idx, val_idx = train_test_split(
        train_idx,
        test_size=val_ratio,
        stratify=labels[train_idx],
        random_state=seed,
    )

    train_loader = DataLoader(
        dataset[train_idx.tolist()],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        dataset[val_idx.tolist()],
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        dataset[test_idx.tolist()],
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
