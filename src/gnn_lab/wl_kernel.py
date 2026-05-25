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

    Returns an (N, D) matrix where each row is the histogram of compressed
    node labels across all WL iterations for graph i.
    """
    graph_labels = _initial_labels(dataset)
    adjs = [_build_adj(d) for d in dataset]

    # Collect all label histograms across h iterations
    all_histograms: list[list[dict[str, int]]] = [[] for _ in range(len(dataset))]

    for _ in range(h + 1):
        for g_idx, (labels, adj) in enumerate(zip(graph_labels, adjs)):
            hist: dict[str, int] = defaultdict(int)
            for node, lbl in labels.items():
                hist[lbl] += 1
            all_histograms[g_idx].append(dict(hist))

        # Relabel: new label = hash(own_label || sorted_neighbour_labels)
        new_graph_labels = []
        for labels, adj in zip(graph_labels, adjs):
            new_labels = {}
            for node, lbl in labels.items():
                neighbour_lbls = sorted(labels[n] for n in adj.get(node, []))
                new_labels[node] = _hash(lbl + "|" + ",".join(neighbour_lbls))
            new_graph_labels.append(new_labels)
        graph_labels = new_graph_labels

    # Build a global label → column-index mapping
    all_labels: set[str] = set()
    for g_hists in all_histograms:
        for hist in g_hists:
            all_labels.update(hist.keys())
    label_to_col = {lbl: i for i, lbl in enumerate(sorted(all_labels))}

    # Assemble feature matrix
    X = np.zeros((len(dataset), len(label_to_col)), dtype=np.float32)
    for g_idx, g_hists in enumerate(all_histograms):
        for hist in g_hists:
            for lbl, cnt in hist.items():
                X[g_idx, label_to_col[lbl]] += cnt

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
