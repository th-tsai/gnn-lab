"""Weisfeiler-Lehman subtree kernel baseline.

This script computes a classical WL graph kernel and classifies graphs with an
SVM, reproducing the 10-fold CV setup used in ``benchmark.py``.  It serves two
purposes:

1. **Baseline** — compare raw WL-SVM accuracy against the GNN models.
2. **Theory bridge** — GIN (Xu et al., 2019) is provably *at least* as
   powerful as the 1-WL test.  If GIN beats WL-SVM, you are seeing that
   expressiveness advantage in practice; if it doesn't, either the dataset
   doesn't require higher expressiveness or the GNN needs more tuning.

See THEORY.md §2 for the theoretical connection.

Usage::

    uv run main.py wl                                    # MUTAG, h=5
    uv run main.py wl --datasets MUTAG PROTEINS IMDB-BINARY
    uv run main.py wl --datasets ENZYMES NCI1 --out result/wl_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from .dataset import load_dataset


def _initial_labels(dataset) -> list[dict[int, str]]:
    """Assign initial node labels by stringifying the raw feature vector.

    Works well for discrete or one-hot features:
      - MUTAG: 7-dim atom-type one-hot → 7 distinct labels.
      - NCI1: 37-dim atom-type one-hot → 37 distinct labels.

    Degrades on continuous features:
      - PROTEINS: 3-dim mostly-continuous features → near-unique label per
        node, which prevents WL hashing from compressing structure. The
        h=5 result effectively reduces to "node features + 1-hop neighbour
        identity", not true WL refinement.

    For continuous features, consider discretizing first (argmax of
    one-hot-like dims, or binning continuous dims).
    """
    graph_labels = []
    for data in dataset:
        if data.x is not None:
            labels = {i: str(data.x[i].tolist()) for i in range(data.num_nodes)}
        else:
            labels = {i: "0" for i in range(data.num_nodes)}
        graph_labels.append(labels)
    return graph_labels


def _build_adj(data) -> dict[int, list[int]]:
    src, dst = data.edge_index
    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in zip(src.tolist(), dst.tolist()):
        adj[u].append(v)
    return adj


def _hash(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:16]  # noqa: S324


def wl_feature_vectors(dataset, h: int = 5) -> np.ndarray:
    """Compute WL subtree kernel feature vectors for all graphs.

    Vectorized via ``scipy.sparse``: neighbour label aggregation uses sparse
    matrix multiplication instead of a Python per-node loop, giving 5–10×
    speedup on PROTEINS.  The histogram-of-neighbour-labels representation is
    mathematically equivalent to sorted-multiset WL for graph classification.

    Returns an ``(N, D)`` matrix where each row is the concatenated label
    histogram across all h+1 WL iterations for graph i.
    """
    import scipy.sparse as sp

    n_graphs = len(dataset)

    # Build flat node array with per-graph offsets
    sizes = np.array([d.num_nodes for d in dataset], dtype=np.int64)
    graph_offsets = np.zeros(n_graphs + 1, dtype=np.int64)
    graph_offsets[1:] = np.cumsum(sizes)
    total_nodes = int(graph_offsets[-1])

    # Map initial string labels to compact integers
    str_to_int: dict[str, int] = {}
    node_labels = np.zeros(total_nodes, dtype=np.int32)
    for g_idx, data in enumerate(dataset):
        off = int(graph_offsets[g_idx])
        for i in range(data.num_nodes):
            key = str(data.x[i].tolist()) if data.x is not None else "0"
            if key not in str_to_int:
                str_to_int[key] = len(str_to_int)
            node_labels[off + i] = str_to_int[key]

    # Build block-diagonal sparse adjacency matrix (all graphs combined)
    src_parts, dst_parts = [], []
    for g_idx, data in enumerate(dataset):
        off = int(graph_offsets[g_idx])
        if data.edge_index.numel() > 0:
            src_parts.append(data.edge_index[0].numpy().astype(np.int64) + off)
            dst_parts.append(data.edge_index[1].numpy().astype(np.int64) + off)
    if src_parts:
        src_all = np.concatenate(src_parts)
        dst_all = np.concatenate(dst_parts)
        A = sp.csr_matrix(
            (np.ones(len(src_all), dtype=np.float32), (dst_all, src_all)),
            shape=(total_nodes, total_nodes),
        )
    else:
        A = sp.csr_matrix((total_nodes, total_nodes), dtype=np.float32)

    # Per-node graph membership for building the feature matrix
    graph_membership = np.repeat(np.arange(n_graphs), sizes)

    # Collect label snapshots across h+1 WL iterations
    label_snapshots: list[np.ndarray] = []
    next_int: int = int(node_labels.max()) + 1

    for iteration in range(h + 1):
        label_snapshots.append(node_labels.copy())
        if iteration == h:
            break

        # Vectorized neighbour label propagation via sparse matrix multiply.
        # One-hot encode current labels → neighbour_counts[v][l] = # neighbours
        # of v with label l (equivalent to the sorted multiset representation
        # for WL refinement but fully vectorised).
        n_labels = int(node_labels.max()) + 1
        one_hot = sp.csr_matrix(
            (np.ones(total_nodes, dtype=np.float32),
             (np.arange(total_nodes, dtype=np.int64), node_labels.astype(np.int64))),
            shape=(total_nodes, n_labels),
        )
        nc = A.dot(one_hot).toarray().astype(np.int32)  # [total_nodes, n_labels]

        # Fully vectorised relabelling: unique rows of [own_label | nc] → new int
        sig = np.hstack([node_labels.reshape(-1, 1), nc])  # [total_nodes, 1+n_labels]
        _, inverse = np.unique(sig, axis=0, return_inverse=True)
        node_labels = inverse.astype(np.int32)
        next_int = int(node_labels.max()) + 1

    # Build feature matrix using numpy vectorised scatter-add
    all_labels_flat = np.concatenate(label_snapshots)          # [total_nodes * (h+1)]
    graph_reps = np.tile(graph_membership, len(label_snapshots))

    unique_cols = np.unique(all_labels_flat)
    label_to_col = {int(lbl): i for i, lbl in enumerate(unique_cols)}
    col_ids = np.vectorize(label_to_col.__getitem__)(all_labels_flat)

    X = np.zeros((n_graphs, len(label_to_col)), dtype=np.float32)
    np.add.at(X, (graph_reps, col_ids), 1.0)
    return X


def run_wl_cv(dataset_name: str, h: int = 5, k: int = 10, seed: int = 42) -> tuple[float, float]:
    dataset = load_dataset(dataset_name)
    y = np.array([int(d.y) for d in dataset])

    print(f"  Computing WL features (h={h}, {len(dataset)} graphs)...", flush=True)
    X = wl_feature_vectors(dataset, h=h)

    # Normalise rows to unit L1 norm (histogram intersection kernel works well)
    row_sums = X.sum(axis=1, keepdims=True)
    X = np.where(row_sums > 0, X / row_sums, X)

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    accs = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        clf = SVC(kernel="rbf", C=1.0, gamma="scale")
        clf.fit(X[train_idx], y[train_idx])
        acc = clf.score(X[test_idx], y[test_idx])
        accs.append(acc)
        print(f"    fold {fold + 1:2d}/{k}  acc={acc:.3f}")
    return float(np.mean(accs)), float(np.std(accs))


def main() -> None:
    p = argparse.ArgumentParser(description="WL subtree kernel + SVM baseline")
    p.add_argument("--datasets", nargs="+", default=["MUTAG"])
    p.add_argument("--h", type=int, default=5, help="WL iterations")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="result/wl_results.json", help="Output JSON path")
    args = p.parse_args()

    results: dict = {}
    for ds in args.datasets:
        print(f"\n=== {ds} | WL-SVM (h={args.h}) ===")
        mean, std = run_wl_cv(ds, h=args.h, k=args.folds, seed=args.seed)
        print(f"  → {mean * 100:.1f} ± {std * 100:.1f}%")
        results[ds] = {"mean": round(mean * 100, 1), "std": round(std * 100, 1)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Merge with existing file so repeated runs accumulate results
    if out.exists():
        existing = json.loads(out.read_text())
        existing.update(results)
        results = existing
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
