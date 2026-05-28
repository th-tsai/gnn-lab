"""Classical ML baselines for graph classification and graph regression.

Usage
-----
    # Graph classification
    uv run main.py baseline --task graph-cls --method wl-svm --dataset MUTAG
    uv run main.py baseline --task graph-cls --method rf --dataset PROTEINS

    # Graph regression
    uv run main.py baseline --task graph-reg --method wl-svr
    uv run main.py baseline --task graph-reg --method rf
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from .dataset import load_dataset, load_zinc


# ── WL subtree kernel ─────────────────────────────────────────────────────────

def _wl_features(dataset, h: int = 5) -> np.ndarray:
    """WL subtree kernel feature matrix: one row per graph.

    Always pass train and test together — the label map must be shared so
    feature indices are consistent across splits.
    """
    adjs, graph_labels = [], []
    for data in dataset:
        ei = data.edge_index
        adj: dict[int, list[int]] = defaultdict(list)
        for s, t in zip(ei[0].tolist(), ei[1].tolist()):
            adj[s].append(t)
        if data.x is not None and data.num_node_features > 0:
            labels = data.x.argmax(dim=1).tolist()
        else:
            deg: dict[int, int] = defaultdict(int)
            for s in ei[0].tolist():
                deg[s] += 1
            labels = [deg[v] for v in range(data.num_nodes)]
        adjs.append(adj)
        graph_labels.append(labels)

    label_map: dict = {}
    uid = 0

    def get_id(key: object) -> int:
        nonlocal uid
        if key not in label_map:
            label_map[key] = uid
            uid += 1
        return label_map[key]

    counters: list[Counter] = [Counter() for _ in dataset]
    for iteration in range(h + 1):
        for i, labels in enumerate(graph_labels):
            for lbl in labels:
                counters[i][get_id((iteration, lbl))] += 1
        if iteration < h:
            graph_labels = [
                [
                    get_id(((iteration, labels[v]), tuple(sorted(labels[u] for u in adj[v]))))
                    for v in range(len(labels))
                ]
                for labels, adj in zip(graph_labels, adjs)
            ]

    X = np.zeros((len(dataset), uid))
    for i, c in enumerate(counters):
        for k, v in c.items():
            X[i, k] = v
    return X


# ── Graph-level features (structure + node feature moments) ──────────────────

def _graph_features(dataset) -> np.ndarray:
    """Structural stats + per-dim node feature mean/std per graph."""
    rows = []
    for data in dataset:
        n = data.num_nodes
        ei = data.edge_index
        deg: dict[int, int] = defaultdict(int)
        for s in ei[0].tolist():
            deg[s] += 1
        e = ei.shape[1] // 2
        feats = [
            n, e,
            2 * e / n if n > 0 else 0.0,
            max(deg.values()) if deg else 0,
            2 * e / (n * (n - 1)) if n > 1 else 0.0,
        ]
        if data.x is not None and data.num_node_features > 0:
            x = data.x.numpy()
            feats.extend(x.mean(axis=0).tolist())
            feats.extend(x.std(axis=0).tolist())
        rows.append(feats)
    return np.array(rows, dtype=float)


# ── Graph classification ──────────────────────────────────────────────────────

def wl_svm(dataset, h: int = 5, folds: int = 10) -> None:
    X = _wl_features(dataset, h=h)
    y = np.array([int(d.y) for d in dataset])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    accs = [
        SVC(kernel="linear", C=1.0).fit(X[tr], y[tr]).score(X[te], y[te])
        for tr, te in skf.split(X, y)
    ]
    print(f"WL-SVM  h={h}, {folds}-fold: {np.mean(accs)*100:.1f} ± {np.std(accs)*100:.1f}%")


def graph_rf(dataset, folds: int = 10) -> None:
    X = _graph_features(dataset)
    y = np.array([int(d.y) for d in dataset])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    accs = [
        RandomForestClassifier(n_estimators=100, random_state=42).fit(X[tr], y[tr]).score(X[te], y[te])
        for tr, te in skf.split(X, y)
    ]
    print(f"RF  {folds}-fold: {np.mean(accs)*100:.1f} ± {np.std(accs)*100:.1f}%")


# ── Graph regression ──────────────────────────────────────────────────────────

def wl_svr(data_root: str = "data", h: int = 5) -> None:
    train_d, _, test_d = load_zinc(root=f"{data_root}/zinc")
    n_train = len(train_d)
    X = _wl_features(list(train_d) + list(test_d), h=h)
    X_tr, X_te = X[:n_train], X[n_train:]
    y_tr = np.array([float(d.y) for d in train_d])
    y_te = np.array([float(d.y) for d in test_d])
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    mae = np.abs(SVR(kernel="linear", C=1.0).fit(X_tr, y_tr).predict(X_te) - y_te).mean()
    print(f"WL-SVR  h={h}  ZINC: MAE = {mae:.4f}")


def reg_rf(data_root: str = "data") -> None:
    train_d, _, test_d = load_zinc(root=f"{data_root}/zinc")
    X_tr, y_tr = _graph_features(train_d), np.array([float(d.y) for d in train_d])
    X_te, y_te = _graph_features(test_d), np.array([float(d.y) for d in test_d])
    mae = np.abs(RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr, y_tr).predict(X_te) - y_te).mean()
    print(f"RF  ZINC: MAE = {mae:.4f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Classical ML baselines")
    p.add_argument("--task", required=True, choices=["graph-cls", "graph-reg"])
    p.add_argument("--method", required=True, help="wl-svm | rf  (graph-cls)  /  wl-svr | rf  (graph-reg)")
    p.add_argument("--dataset", default=None, help="TUDataset name for graph-cls (default: MUTAG)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--wl-h", type=int, default=5)
    args = p.parse_args()

    if args.task == "graph-cls":
        ds = load_dataset(args.dataset or "MUTAG", root=args.data_root)
        if args.method == "wl-svm":
            wl_svm(ds, h=args.wl_h, folds=args.folds)
        elif args.method == "rf":
            graph_rf(ds, folds=args.folds)
        else:
            raise SystemExit(f"Unknown method '{args.method}'. Choose: wl-svm, rf")

    elif args.task == "graph-reg":
        if args.method == "wl-svr":
            wl_svr(data_root=args.data_root, h=args.wl_h)
        elif args.method == "rf":
            reg_rf(data_root=args.data_root)
        else:
            raise SystemExit(f"Unknown method '{args.method}'. Choose: wl-svr, rf")


if __name__ == "__main__":
    main()
