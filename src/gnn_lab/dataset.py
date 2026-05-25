from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import OneHotDegree
from torch_geometric.utils import degree


# ---------------------------------------------------------------------------
# Graph classification — TU datasets
# ---------------------------------------------------------------------------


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
    num_workers: int = 0,
    pin_memory: bool = False,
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

    train_loader = DataLoader(dataset[train_idx.tolist()], batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(dataset[val_idx.tolist()], batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(dataset[test_idx.tolist()], batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader


def load_ogb_graph_dataset(name: str, root: str = "data/ogb"):
    """Load an OGB graph classification dataset (e.g. ogbg-molhiv).

    Returns (dataset, split_dict) where split_dict has keys 'train', 'valid', 'test'
    containing index arrays for the canonical OGB split.
    """
    try:
        from ogb.graphproppred import PygGraphPropPredDataset
    except ImportError as exc:
        raise SystemExit("ogb not found — install with: uv add ogb") from exc
    dataset = PygGraphPropPredDataset(name=name, root=root)
    return dataset, dataset.get_idx_split()


def get_simple_loaders(
    dataset,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    torch.manual_seed(seed)
    dataset = dataset[torch.randperm(len(dataset))]
    n = len(dataset)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test
    train_loader = DataLoader(dataset[:n_train], batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(dataset[n_train : n_train + n_val], batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(dataset[n_train + n_val :], batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Node classification
# ---------------------------------------------------------------------------


def load_planetoid(name: str, root: str = "data/planetoid") -> "Planetoid":
    """Load a Planetoid dataset (Cora, Citeseer, PubMed) for node classification.

    Returns a single-graph dataset; access as ``dataset[0]`` for the Data object.
    The data has ``train_mask``, ``val_mask``, ``test_mask`` attributes.
    """
    from torch_geometric.datasets import Planetoid
    return Planetoid(root=root, name=name)


def load_ogbn(name: str, root: str = "data/ogb"):
    """Load an OGB node classification dataset (ogbn-arxiv, ogbn-products, etc.).

    Returns (dataset, split_dict) where split_dict has keys 'train', 'valid', 'test'
    containing index tensors for the canonical OGB split.
    """
    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError as exc:
        raise SystemExit("ogb not found — install with: uv add ogb") from exc
    dataset = PygNodePropPredDataset(name=name, root=root)
    return dataset, dataset.get_idx_split()


def load_benchmark_gnn(name: str, split: str = "train", root: str = "data/benchmark"):
    """Load a GNNBenchmarkDataset (PATTERN, CLUSTER, MNIST, CIFAR10, etc.).

    These are inductive multi-graph datasets with node labels.
    ``split`` should be one of ``"train"``, ``"val"``, ``"test"``.
    """
    from torch_geometric.datasets import GNNBenchmarkDataset
    return GNNBenchmarkDataset(root=root, name=name, split=split)


# ---------------------------------------------------------------------------
# Graph regression
# ---------------------------------------------------------------------------


def load_zinc(subset: bool = True, root: str = "data/zinc") -> tuple:
    """Load the ZINC molecular graph regression dataset.

    ``subset=True`` uses the 12k-graph subset (standard benchmark).
    Returns (train_dataset, val_dataset, test_dataset); targets are
    penalized logP values stored in ``data.y`` (shape [1]).
    """
    from torch_geometric.datasets import ZINC
    train_d = ZINC(root=root, subset=subset, split="train")
    val_d = ZINC(root=root, subset=subset, split="val")
    test_d = ZINC(root=root, subset=subset, split="test")
    return train_d, val_d, test_d


def load_qm9(root: str = "data/qm9"):
    """Load the QM9 quantum chemistry dataset (130k molecules, 19 targets).

    Targets are accessed as ``data.y[:, target_idx]``.
    Common targets: 7 = U0 (internal energy at 0K).
    Returns the full dataset; caller is responsible for splitting.
    """
    from torch_geometric.datasets import QM9
    return QM9(root=root)


def load_ogb_regression(name: str, root: str = "data/ogb"):
    """Load an OGB graph-level regression dataset (ogbg-molesol, etc.).

    Returns (dataset, split_dict) with the canonical OGB split.
    """
    try:
        from ogb.graphproppred import PygGraphPropPredDataset
    except ImportError as exc:
        raise SystemExit("ogb not found — install with: uv add ogb") from exc
    dataset = PygGraphPropPredDataset(name=name, root=root)
    return dataset, dataset.get_idx_split()


# ---------------------------------------------------------------------------
# Edge regression
# ---------------------------------------------------------------------------


def load_ogbl_collab(root: str = "data/ogb"):
    """Load ogbl-collab for edge-weight regression.

    ogbl-collab is a collaboration network where each edge carries a year
    and a weight (number of co-authored papers).  This function returns
    ``(dataset, edge_split)`` where ``edge_split`` has keys
    ``"train"``, ``"valid"``, ``"test"`` with edge index and weight tensors.
    """
    try:
        from ogb.linkproppred import PygLinkPropPredDataset
    except ImportError as exc:
        raise SystemExit("ogb not found — install with: uv add ogb") from exc
    dataset = PygLinkPropPredDataset(name="ogbl-collab", root=root)
    return dataset, dataset.get_edge_split()
