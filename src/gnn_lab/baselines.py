"""Classical and non-DL graph classification baselines.

Usage via CLI::

    uv run main.py baseline --method feature-mlp --dataset MUTAG
    uv run main.py baseline --method graph-stats-rf --dataset PROTEINS
    uv run main.py baseline --method wl-svm --dataset MUTAG
    uv run main.py baseline --method graph2vec --dataset MUTAG  # requires karateclub
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from torch_geometric.utils import to_networkx

from .dataset import load_dataset


def feature_mlp_cv(
    dataset_name: str,
    k: int = 10,
    hparams: dict | None = None,
    seed: int = 42,
) -> tuple[float, float, list[float]]:
    """Features-only baseline: mean-pool node features per graph, then MLP."""
    hparams = hparams or {"hidden": (128,), "lr": 1e-3, "dropout": 0.1, "max_iter": 300}
    dataset = load_dataset(dataset_name)
    X = np.array([
        d.x.float().numpy().mean(axis=0) if d.x is not None else np.zeros(1)
        for d in dataset
    ])
    labels = np.array([int(d.y) for d in dataset])

    clf = MLPClassifier(
        hidden_layer_sizes=hparams.get("hidden", (128,)),
        learning_rate_init=hparams.get("lr", 1e-3),
        dropout=hparams.get("dropout", 0.1) if hasattr(MLPClassifier, "dropout") else 0,
        max_iter=hparams.get("max_iter", 300),
        random_state=seed,
    )
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    accs = []
    for train_idx, test_idx in skf.split(X, labels):
        clf.set_params(random_state=seed)
        clf.fit(X[train_idx], labels[train_idx])
        accs.append(float(clf.score(X[test_idx], labels[test_idx])))
    return float(np.mean(accs)), float(np.std(accs)), accs


def _graph_stats(data, include_features: bool = True) -> np.ndarray:
    import networkx as nx
    G = to_networkx(data, to_undirected=True)
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    degrees = [d for _, d in G.degree()]
    avg_deg = float(np.mean(degrees)) if degrees else 0.0
    max_deg = float(max(degrees)) if degrees else 0.0
    cc = nx.average_clustering(G)
    n_comp = nx.number_connected_components(G)
    try:
        assort = nx.degree_assortativity_coefficient(G)
    except Exception:
        assort = 0.0
    feats = [n, m, density, avg_deg, max_deg, cc, n_comp, assort]
    if include_features and data.x is not None:
        feats.extend(data.x.float().numpy().mean(axis=0).tolist())
    return np.array(feats, dtype=np.float32)


def graph_stats_rf_cv(
    dataset_name: str,
    k: int = 10,
    hparams: dict | None = None,
    seed: int = 42,
    include_features: bool = True,
) -> tuple[float, float, list[float]]:
    """Graph statistics + RandomForest baseline."""
    hparams = hparams or {"n_estimators": 300, "max_depth": None, "min_samples_split": 2, "max_features": "sqrt"}
    dataset = load_dataset(dataset_name)
    print(f"  Computing graph stats for {len(dataset)} graphs...", flush=True)
    X = np.array([_graph_stats(d, include_features=include_features) for d in dataset])
    labels = np.array([int(d.y) for d in dataset])

    clf = RandomForestClassifier(
        n_estimators=hparams.get("n_estimators", 300),
        max_depth=hparams.get("max_depth", None),
        min_samples_split=hparams.get("min_samples_split", 2),
        max_features=hparams.get("max_features", "sqrt"),
        random_state=seed,
    )
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    accs = []
    for train_idx, test_idx in skf.split(X, labels):
        clf.fit(X[train_idx], labels[train_idx])
        accs.append(float(clf.score(X[test_idx], labels[test_idx])))
    return float(np.mean(accs)), float(np.std(accs)), accs


def graph2vec_cv(
    dataset_name: str,
    k: int = 10,
    hparams: dict | None = None,
    seed: int = 42,
) -> tuple[float, float, list[float]]:
    """Graph2Vec (Narayanan et al. 2017): learn unsupervised whole-graph
    embeddings from rooted subgraph patterns (WL subtrees), then fit SVC.

    Sits in the 'structure-only' column of the baseline matrix, alongside
    WL-SVM — but uses learned embeddings instead of an explicit kernel.
    Typically weaker than WL-SVM on TU datasets because it ignores
    continuous node features (uses only degree/node-label as initial labels).
    """
    try:
        from karateclub import Graph2Vec
    except ImportError as exc:
        raise SystemExit("karateclub not found — install with: uv add karateclub") from exc

    hparams = hparams or {"dimensions": 128, "wl_iterations": 2, "workers": 4}
    dataset = load_dataset(dataset_name)
    graphs_nx = [to_networkx(d, node_attrs=["x"] if d.x is not None else []) for d in dataset]
    labels = np.array([int(d.y) for d in dataset])

    model = Graph2Vec(
        wl_iterations=hparams["wl_iterations"],
        dimensions=hparams["dimensions"],
        workers=hparams.get("workers", 4),
        seed=seed,
    )
    model.fit(graphs_nx)
    X = model.get_embedding()

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    accs = []
    for train_idx, test_idx in skf.split(X, labels):
        clf = SVC(kernel="rbf", C=hparams.get("C", 1.0))
        clf.fit(X[train_idx], labels[train_idx])
        accs.append(float(clf.score(X[test_idx], labels[test_idx])))
    return float(np.mean(accs)), float(np.std(accs)), accs


_METHODS = {
    "feature-mlp": feature_mlp_cv,
    "graph-stats-rf": graph_stats_rf_cv,
    "graph2vec": graph2vec_cv,
}


def main() -> None:
    p = argparse.ArgumentParser(description="Classical graph classification baselines")
    p.add_argument("--method", required=True, choices=list(_METHODS), help="Baseline method")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-features", action="store_true", help="Disable node features (graph-stats-rf only)")
    args = p.parse_args()

    fn = _METHODS[args.method]
    kwargs: dict = {"dataset_name": args.dataset, "k": args.folds, "seed": args.seed}
    if args.method == "graph-stats-rf":
        kwargs["include_features"] = not args.no_features

    print(f"=== {args.dataset} | {args.method} ===")
    mean, std, fold_accs = fn(**kwargs)
    print(f"  → {mean * 100:.1f} ± {std * 100:.1f}%")
    print(f"  Fold accs: {[f'{a * 100:.1f}' for a in fold_accs]}")


if __name__ == "__main__":
    main()
