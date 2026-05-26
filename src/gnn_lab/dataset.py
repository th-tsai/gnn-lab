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
        max_degree = max(
            int(degree(d.edge_index[0], num_nodes=d.num_nodes).max()) for d in dataset
        )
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
    train_loader = DataLoader(
        dataset[:n_train],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        dataset[n_train : n_train + n_val],
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        dataset[n_train + n_val :],
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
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


def load_movielens(root: str = "data/movielens", variant: str = "MovieLens100K"):
    """Load MovieLens for bipartite edge regression (rating prediction).

    Users and movies are nodes; ratings (1–5) are edge regression targets.
    ``variant``: ``"MovieLens100K"`` (100K ratings, fast) or
    ``"MovieLens1M"`` (1M ratings, slower).

    Treated as a homogeneous graph here (user/movie nodes share a feature
    space via zero-padding). Heterogeneous handling via ``HeteroConv`` is
    out of scope for this lab.
    """
    try:
        if variant == "MovieLens1M":
            from torch_geometric.datasets import MovieLens1M

            return MovieLens1M(root=root)
        from torch_geometric.datasets import MovieLens100K

        return MovieLens100K(root=root)
    except (ImportError, AttributeError) as exc:
        raise SystemExit(
            f"MovieLens{variant} requires torch_geometric>=2.3 — "
            "update with: uv add torch_geometric"
        ) from exc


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


# ---------------------------------------------------------------------------
# Link prediction
# ---------------------------------------------------------------------------


def load_ogbl(name: str, root: str = "data/ogbl"):
    """Load an OGB link prediction dataset (ogbl-collab, ogbl-ddi, ogbl-citation2).

    Returns ``(dataset, split_dict)`` with canonical OGB train/valid/test edge splits.
    ``split_dict["train"]["edge"]`` has shape ``[num_edges, 2]`` (positive edges).
    Val/test splits for ogbl-collab and ogbl-ddi also include pre-sampled negative
    edges in ``split_dict["valid"]["edge_neg"]``.
    """
    try:
        from ogb.linkproppred import PygLinkPropPredDataset
    except ImportError as exc:
        raise SystemExit("ogb not found — install with: uv add ogb") from exc
    dataset = PygLinkPropPredDataset(name=name, root=root)
    return dataset, dataset.get_edge_split()


# ---------------------------------------------------------------------------
# Graph anomaly detection
# ---------------------------------------------------------------------------


def load_elliptic(root: str = "data/elliptic"):
    """Bitcoin transaction graph for anomaly detection.

    Nodes = transactions, edges = payment flows.
    ``data.y``: 0 = licit, 1 = illicit (anomalous). ~2% anomaly rate.
    Temporal dataset (49 time steps) — used here as a static snapshot.
    """
    try:
        from torch_geometric.datasets import EllipticBitcoinDataset
    except (ImportError, AttributeError) as exc:
        raise SystemExit(
            "EllipticBitcoinDataset requires torch_geometric>=2.3 — "
            "update with: uv add torch_geometric"
        ) from exc
    return EllipticBitcoinDataset(root=root)


_PYGOD_ALIASES: dict[str, str] = {
    # pygod-team removed the original real-world fraud graphs; map to injected equivalents
    "Amazon": "inj_amazon",
    "YelpChi": "inj_flickr",  # closest available substitute
}


def load_pygod_dataset(name: str, cache_dir: str | None = None):
    """Load a PYGOD anomaly detection dataset (YelpChi, Amazon, etc.).

    Returns a PyG ``Data`` object.  For injected datasets, ``data.y`` uses
    multi-class anomaly labels: 0=inlier, 1=contextual, 2=structural, 3=both.
    Callers should binarize with ``(data.y != 0).int()`` as needed.
    Requires: ``uv add pygod``.

    Note: pygod removed the original Amazon/YelpChi fraud graphs; requests for
    those names are silently redirected to injected equivalents (see
    ``_PYGOD_ALIASES``).
    """
    try:
        import pygod  # noqa: F401 — verify package is installed
    except ImportError as exc:
        raise SystemExit("pygod not found — install with: uv add pygod") from exc

    import os
    import shutil

    import requests

    resolved = _PYGOD_ALIASES.get(name, name)
    if resolved != name:
        import warnings

        warnings.warn(
            f"pygod dataset '{name}' was removed from the upstream repo; "
            f"loading '{resolved}' instead (injected-anomaly version).",
            UserWarning,
            stacklevel=2,
        )

    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser("~"), ".pygod", "data")
    file_path = os.path.join(cache_dir, resolved + ".pt")
    zip_path = os.path.join(cache_dir, resolved + ".pt.zip")

    if not os.path.exists(file_path):
        url = f"https://github.com/pygod-team/data/raw/main/{resolved}.pt.zip"
        os.makedirs(cache_dir, exist_ok=True)
        r = requests.get(url, stream=True, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(
                f"Failed to download pygod dataset '{resolved}' "
                f"(HTTP {r.status_code}) from:\n  {url}"
            )
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        shutil.unpack_archive(zip_path, cache_dir)

    # PyTorch >= 2.6 defaults weights_only=True, which rejects PyG Data objects
    # serialised with older pickle.  This file is from pygod's official repo so
    # weights_only=False is safe here.
    return torch.load(file_path, weights_only=False)
