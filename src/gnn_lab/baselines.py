"""Classical and non-DL baselines for graph, node, and edge tasks.

Graph classification
--------------------
    uv run main.py baseline --method feature-mlp --dataset MUTAG
    uv run main.py baseline --method graph-stats-rf --dataset PROTEINS
    uv run main.py baseline --method graph2vec --dataset MUTAG

Node classification
-------------------
    uv run main.py baseline --method node-mlp --dataset Cora
    uv run main.py baseline --method label-prop --dataset Cora

Graph regression
----------------
    uv run main.py baseline --method reg-mean --dataset zinc
    uv run main.py baseline --method reg-feature-mlp --dataset zinc

Edge regression
---------------
    uv run main.py baseline --method edge-mean --dataset ogbl-collab
    uv run main.py baseline --method edge-dot --dataset ogbl-collab
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC
from torch_geometric.utils import to_networkx

from .dataset import load_dataset


# ---------------------------------------------------------------------------
# Graph classification baselines
# ---------------------------------------------------------------------------


def feature_mlp_cv(
    dataset_name: str,
    k: int = 10,
    hparams: dict | None = None,
    seed: int = 42,
) -> tuple[float, float, list[float]]:
    """Features-only baseline: mean-pool node features per graph, then MLP."""
    hparams = hparams or {"hidden": (128,), "lr": 1e-3, "max_iter": 300}
    dataset = load_dataset(dataset_name)
    X = np.array([
        d.x.float().numpy().mean(axis=0) if d.x is not None else np.zeros(1)
        for d in dataset
    ])
    labels = np.array([int(d.y) for d in dataset])

    clf = MLPClassifier(
        hidden_layer_sizes=hparams.get("hidden", (128,)),
        learning_rate_init=hparams.get("lr", 1e-3),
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
    """Graph2Vec (Narayanan et al. 2017): unsupervised whole-graph embeddings + SVC.

    Sits in the 'structure-only' column of the baseline matrix.  Typically
    weaker than WL-SVM on TU datasets.  Requires: ``uv add karateclub``.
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


# ---------------------------------------------------------------------------
# Node classification baselines
# ---------------------------------------------------------------------------


def node_mlp_baseline(
    dataset_name: str,
    source: str = "planetoid",
    seed: int = 42,
) -> dict:
    """Features-only MLP on node features (ignores graph structure).

    Isolates the contribution of node features.  If this matches GNN accuracy,
    the graph structure is not contributing meaningful signal.
    """
    from sklearn.neural_network import MLPClassifier as MLP
    from .dataset import load_planetoid
    if source != "planetoid":
        raise NotImplementedError("node-mlp baseline currently supports Planetoid only")
    dataset = load_planetoid(dataset_name)
    data = dataset[0]
    X = data.x.float().numpy()
    y = data.y.numpy()
    train_mask = data.train_mask.numpy()
    val_mask = data.val_mask.numpy()
    test_mask = data.test_mask.numpy()

    clf = MLP(hidden_layer_sizes=(128, 64), max_iter=500, random_state=seed)
    clf.fit(X[train_mask], y[train_mask])
    val_acc = float(clf.score(X[val_mask], y[val_mask]))
    test_acc = float(clf.score(X[test_mask], y[test_mask]))
    return {"val_acc": val_acc, "test_acc": test_acc}


def label_propagation_baseline(
    dataset_name: str,
    source: str = "planetoid",
    alpha: float = 0.85,
    max_iter: int = 30,
    seed: int = 42,
) -> dict:
    """Label Propagation on the graph (structure-only via semi-supervised spreading).

    Uses sklearn's LabelSpreading which applies graph-based label propagation.
    Only uses graph structure (via adjacency) and training labels.
    """
    from scipy.sparse import csr_matrix
    from sklearn.semi_supervised import LabelSpreading
    from .dataset import load_planetoid
    if source != "planetoid":
        raise NotImplementedError("label-prop baseline currently supports Planetoid only")
    dataset = load_planetoid(dataset_name)
    data = dataset[0]
    X = data.x.float().numpy()
    y = data.y.numpy()
    train_mask = data.train_mask.numpy()
    val_mask = data.val_mask.numpy()
    test_mask = data.test_mask.numpy()

    # Build adjacency as affinity matrix for LabelSpreading
    src = data.edge_index[0].numpy()
    dst = data.edge_index[1].numpy()
    n = data.num_nodes
    aff = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))

    y_partial = np.full(n, -1)
    y_partial[train_mask] = y[train_mask]

    clf = LabelSpreading(kernel="precomputed", alpha=alpha, max_iter=max_iter)
    clf.fit(aff.toarray(), y_partial)
    pred = clf.predict(aff.toarray())

    val_acc = float((pred[val_mask] == y[val_mask]).mean())
    test_acc = float((pred[test_mask] == y[test_mask]).mean())
    return {"val_acc": val_acc, "test_acc": test_acc}


# ---------------------------------------------------------------------------
# Graph regression baselines
# ---------------------------------------------------------------------------


def reg_mean_baseline(dataset_name: str, seed: int = 42) -> dict:
    """Predict the training-set mean for every test example.

    This is the floor for regression.  A GNN that barely beats this hasn't
    learned any non-trivial relationship.
    """
    from .dataset import load_zinc
    if dataset_name.lower() != "zinc":
        raise NotImplementedError("reg-mean baseline currently supports ZINC only")
    import torch.nn.functional as F
    import torch
    train_d, val_d, test_d = load_zinc()
    train_ys = torch.cat([d.y for d in train_d]).float()
    mean_pred = train_ys.mean().item()
    val_ys = torch.cat([d.y for d in val_d]).float()
    test_ys = torch.cat([d.y for d in test_d]).float()
    val_mae = float(torch.abs(val_ys - mean_pred).mean())
    test_mae = float(torch.abs(test_ys - mean_pred).mean())
    return {"train_mean": mean_pred, "val_mae": val_mae, "test_mae": test_mae}


def reg_feature_mlp(dataset_name: str, seed: int = 42) -> dict:
    """Features-only MLP regression on mean-pooled node features."""
    from .dataset import load_zinc
    if dataset_name.lower() != "zinc":
        raise NotImplementedError("reg-feature-mlp baseline currently supports ZINC only")
    train_d, val_d, test_d = load_zinc()

    def _to_X_y(split):
        X = np.array([
            d.x.float().numpy().mean(axis=0) if d.x is not None else np.zeros(1)
            for d in split
        ])
        y = np.array([float(d.y) for d in split])
        return X, y

    X_train, y_train = _to_X_y(train_d)
    X_val, y_val = _to_X_y(val_d)
    X_test, y_test = _to_X_y(test_d)

    clf = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=seed)
    clf.fit(X_train, y_train)
    val_mae = float(np.abs(clf.predict(X_val) - y_val).mean())
    test_mae = float(np.abs(clf.predict(X_test) - y_test).mean())
    return {"val_mae": val_mae, "test_mae": test_mae}


# ---------------------------------------------------------------------------
# Edge regression baselines
# ---------------------------------------------------------------------------


def edge_mean_baseline(dataset_name: str = "ogbl-collab") -> dict:
    """Predict the training edge-weight mean for every test edge."""
    from .dataset import load_ogbl_collab
    if dataset_name != "ogbl-collab":
        raise NotImplementedError("edge-mean baseline currently supports ogbl-collab only")
    import torch
    dataset, edge_split = load_ogbl_collab()
    train_w = edge_split["train"]["weight"].float()
    val_w = edge_split["valid"]["weight"].float()
    test_w = edge_split["test"]["weight"].float()
    mean_pred = train_w.mean().item()
    val_mae = float(torch.abs(val_w - mean_pred).mean())
    test_mae = float(torch.abs(test_w - mean_pred).mean())
    return {"train_mean": mean_pred, "val_mae": val_mae, "test_mae": test_mae}


def edge_dot_baseline(dataset_name: str = "ogbl-collab", seed: int = 42) -> dict:
    """Random node embedding dot-product baseline (untrained).

    Generates random node embeddings and uses dot products as edge scores.
    This is the untrained version of the GNN edge regression model.
    """
    import torch
    from .dataset import load_ogbl_collab
    if dataset_name != "ogbl-collab":
        raise NotImplementedError("edge-dot baseline currently supports ogbl-collab only")
    torch.manual_seed(seed)
    dataset, edge_split = load_ogbl_collab()
    data = dataset[0]
    dim = 64
    emb = torch.randn(data.num_nodes, dim)

    def _score(edges):
        src, dst = edges["edge"][:, 0], edges["edge"][:, 1]
        return (emb[src] * emb[dst]).sum(dim=-1)

    def _mae(edges):
        preds = _score(edges)
        w = edges["weight"].float()
        return float(torch.abs(preds - w).mean())

    return {
        "val_mae": _mae(edge_split["valid"]),
        "test_mae": _mae(edge_split["test"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_GRAPH_METHODS = {
    "feature-mlp": feature_mlp_cv,
    "graph-stats-rf": graph_stats_rf_cv,
    "graph2vec": graph2vec_cv,
}

_NODE_METHODS = {
    "node-mlp": node_mlp_baseline,
    "label-prop": label_propagation_baseline,
}

_REG_METHODS = {
    "reg-mean": reg_mean_baseline,
    "reg-feature-mlp": reg_feature_mlp,
}

_EDGE_METHODS = {
    "edge-mean": edge_mean_baseline,
    "edge-dot": edge_dot_baseline,
}

_ALL_METHODS = {**_GRAPH_METHODS, **_NODE_METHODS, **_REG_METHODS, **_EDGE_METHODS}


def main() -> None:
    p = argparse.ArgumentParser(description="Classical baselines for graph/node/regression/edge tasks")
    p.add_argument("--method", required=True, choices=list(_ALL_METHODS), help="Baseline method")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--source", default="planetoid", choices=["planetoid", "ogbn"],
                   help="Dataset source (node classification only)")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-features", action="store_true", help="Disable node features (graph-stats-rf only)")
    args = p.parse_args()

    print(f"=== {args.dataset} | {args.method} ===")

    if args.method in _GRAPH_METHODS:
        fn = _GRAPH_METHODS[args.method]
        kwargs: dict = {"dataset_name": args.dataset, "k": args.folds, "seed": args.seed}
        if args.method == "graph-stats-rf":
            kwargs["include_features"] = not args.no_features
        mean, std, fold_accs = fn(**kwargs)
        print(f"  → {mean * 100:.1f} ± {std * 100:.1f}%")
        print(f"  Fold accs: {[f'{a * 100:.1f}' for a in fold_accs]}")

    elif args.method in _NODE_METHODS:
        fn = _NODE_METHODS[args.method]
        result = fn(dataset_name=args.dataset, source=args.source, seed=args.seed)
        print(f"  Val Acc:  {result['val_acc'] * 100:.1f}%")
        print(f"  Test Acc: {result['test_acc'] * 100:.1f}%")

    elif args.method in _REG_METHODS:
        fn = _REG_METHODS[args.method]
        result = fn(dataset_name=args.dataset, seed=args.seed)
        print(f"  Val MAE:  {result['val_mae']:.4f}")
        print(f"  Test MAE: {result['test_mae']:.4f}")

    else:  # edge methods
        fn = _EDGE_METHODS[args.method]
        result = fn(dataset_name=args.dataset)
        print(f"  Val MAE:  {result['val_mae']:.4f}")
        print(f"  Test MAE: {result['test_mae']:.4f}")


if __name__ == "__main__":
    main()
