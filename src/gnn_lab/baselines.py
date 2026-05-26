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

Link prediction
---------------
    uv run main.py baseline --method link-cn --dataset ogbl-collab
    uv run main.py baseline --method link-aa --dataset ogbl-collab
    uv run main.py baseline --method link-ra --dataset ogbl-collab

Anomaly detection
-----------------
    uv run main.py baseline --method anomaly-isoforest --dataset elliptic
    uv run main.py baseline --method anomaly-lof --dataset elliptic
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

def node2vec_lr_baseline(
    dataset_name: str,
    source: str = "planetoid",
    embedding_dim: int = 128,
    walk_length: int = 20,
    context_size: int = 10,
    walks_per_node: int = 10,
    epochs: int = 50,
    seed: int = 42,
) -> dict:
    """Node2Vec embeddings + LogisticRegression (structure-only node baseline).

    Isolates the contribution of graph structure via random walks.  If this
    matches GNN accuracy, the GNN isn't learning beyond local structural
    patterns.  Requires: torch_geometric.
    """
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from .dataset import load_planetoid

    if source != "planetoid":
        raise NotImplementedError("node2vec-lr baseline currently supports Planetoid only")

    try:
        from torch_geometric.nn import Node2Vec
    except ImportError as exc:
        raise SystemExit("Node2Vec requires torch_geometric") from exc

    dataset = load_planetoid(dataset_name)
    data = dataset[0]
    torch.manual_seed(seed)

    model = Node2Vec(
        data.edge_index,
        embedding_dim=embedding_dim,
        walk_length=walk_length,
        context_size=context_size,
        walks_per_node=walks_per_node,
        num_nodes=data.num_nodes,
        sparse=True,
    )
    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.01)

    model.train()
    for _ in range(epochs):
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw, neg_rw)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        X = model().numpy()

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    y = data.y.numpy()
    train_mask, val_mask, test_mask = (
        data.train_mask.numpy(), data.val_mask.numpy(), data.test_mask.numpy()
    )
    clf = LogisticRegression(max_iter=1000, random_state=seed, C=1.0)
    clf.fit(X[train_mask], y[train_mask])
    return {
        "val_acc": float(clf.score(X[val_mask], y[val_mask])),
        "test_acc": float(clf.score(X[test_mask], y[test_mask])),
    }


def correct_and_smooth_baseline(
    dataset_name: str,
    source: str = "planetoid",
    seed: int = 42,
) -> dict:
    """Correct & Smooth (Huang et al., 2021) — features+structure non-DL baseline.

    Step 1 (Correct): spread label-propagation residuals from training nodes.
    Step 2 (Smooth): smooth soft predictions over the graph.
    Base model: MLP on node features.  Uses PyG's CorrectAndSmooth.
    """
    import torch
    from sklearn.neural_network import MLPClassifier as MLP
    from .dataset import load_planetoid

    if source != "planetoid":
        raise NotImplementedError("C&S baseline currently supports Planetoid only")

    try:
        from torch_geometric.nn import CorrectAndSmooth
    except ImportError as exc:
        raise SystemExit("CorrectAndSmooth requires torch_geometric>=2.0") from exc

    dataset = load_planetoid(dataset_name)
    data = dataset[0]
    X = data.x.float().numpy()
    y = data.y.numpy()
    train_mask, val_mask, test_mask = (
        data.train_mask.numpy(), data.val_mask.numpy(), data.test_mask.numpy()
    )

    clf = MLP(hidden_layer_sizes=(256, 128), max_iter=500, random_state=seed)
    clf.fit(X[train_mask], y[train_mask])
    y_soft = torch.tensor(clf.predict_proba(X), dtype=torch.float32)

    y_train = torch.full((data.num_nodes,), -1, dtype=torch.long)
    y_train[train_mask] = torch.tensor(y[train_mask], dtype=torch.long)
    mask_t = torch.from_numpy(train_mask)

    cs = CorrectAndSmooth(
        num_correction_layers=50, correction_alpha=0.5,
        num_smoothing_layers=50, smoothing_alpha=0.5,
        autoscale=True,
    )
    y_soft = cs.correct(y_soft, y_train, mask_t, data.edge_index)
    y_soft = cs.smooth(y_soft, y_train, mask_t, data.edge_index)

    y_pred = y_soft.argmax(dim=1).numpy()
    return {
        "val_acc": float((y_pred[val_mask] == y[val_mask]).mean()),
        "test_acc": float((y_pred[test_mask] == y[test_mask]).mean()),
    }


_NODE_METHODS = {
    "node-mlp": node_mlp_baseline,
    "label-prop": label_propagation_baseline,
    "node2vec-lr": node2vec_lr_baseline,
    "correct-and-smooth": correct_and_smooth_baseline,
}

def graph_stats_rf_regression(
    dataset_name: str,
    seed: int = 42,
    include_features: bool = True,
) -> dict:
    """Graph statistics + RandomForestRegressor for graph regression.

    Same per-graph features as ``graph_stats_rf_cv`` (structure + optional
    mean-pooled node features) but fitted with a regression objective.
    Provides the features+structure non-DL baseline for ZINC.
    """
    from sklearn.ensemble import RandomForestRegressor
    from .dataset import load_zinc

    if dataset_name.lower() != "zinc":
        raise NotImplementedError("graph-stats-rf-reg baseline currently supports ZINC only")

    train_d, val_d, test_d = load_zinc()

    def _to_X_y(split):
        X = np.array([_graph_stats(d, include_features=include_features) for d in split])
        y = np.array([float(d.y) for d in split])
        return X, y

    print("  Computing graph stats for ZINC splits...", flush=True)
    X_train, y_train = _to_X_y(train_d)
    X_val, y_val = _to_X_y(val_d)
    X_test, y_test = _to_X_y(test_d)

    clf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)
    return {
        "val_mae": float(np.abs(clf.predict(X_val) - y_val).mean()),
        "test_mae": float(np.abs(clf.predict(X_test) - y_test).mean()),
    }


def morgan_fingerprint_rf(
    dataset_name: str,
    radius: int = 2,
    n_bits: int = 2048,
    seed: int = 42,
) -> dict:
    """Morgan fingerprint + RandomForestRegressor for molecular regression.

    Standard non-DL molecular baseline.  Morgan fingerprints capture circular
    substructures up to ``radius`` hops.  Requires: ``uv add rdkit-pypi``
    (or conda install rdkit).  ZINC must be loaded before calling — the
    dataset's ``smiles`` attribute must be present.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise SystemExit(
            "rdkit not found — install with: uv add rdkit-pypi  "
            "(or: conda install -c conda-forge rdkit)"
        ) from exc

    from sklearn.ensemble import RandomForestRegressor
    from .dataset import load_zinc

    if dataset_name.lower() != "zinc":
        raise NotImplementedError("morgan-fp-rf baseline currently supports ZINC only")

    train_d, val_d, test_d = load_zinc()

    def _fp(d) -> np.ndarray | None:
        smi = getattr(d, "smiles", None)
        if smi is None:
            return None
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))

    def _split_to_X_y(split):
        Xs, ys = [], []
        for d in split:
            fp = _fp(d)
            if fp is not None:
                Xs.append(fp); ys.append(float(d.y))
        return np.array(Xs), np.array(ys)

    print("  Computing Morgan fingerprints...", flush=True)
    X_tr, y_tr = _split_to_X_y(train_d)
    X_va, y_va = _split_to_X_y(val_d)
    X_te, y_te = _split_to_X_y(test_d)

    if len(X_tr) == 0:
        raise SystemExit("No SMILES found in ZINC split — cannot compute Morgan fingerprints.")

    clf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    return {
        "val_mae": float(np.abs(clf.predict(X_va) - y_va).mean()),
        "test_mae": float(np.abs(clf.predict(X_te) - y_te).mean()),
    }


_REG_METHODS = {
    "reg-mean": reg_mean_baseline,
    "reg-feature-mlp": reg_feature_mlp,
    "reg-graph-stats-rf": graph_stats_rf_regression,
    "reg-morgan-fp-rf": morgan_fingerprint_rf,
}

_EDGE_METHODS = {
    "edge-mean": edge_mean_baseline,
    "edge-dot": edge_dot_baseline,
}


# ---------------------------------------------------------------------------
# Link prediction baselines (structural heuristics)
# ---------------------------------------------------------------------------


def _hits_at_k(pos_scores: np.ndarray, neg_scores: np.ndarray, k: int) -> float:
    """Fraction of positive edges that rank in top-K against all negatives."""
    hits = 0
    for s in pos_scores:
        rank = int((neg_scores >= s).sum()) + 1
        if rank <= k:
            hits += 1
    return hits / len(pos_scores) if len(pos_scores) > 0 else 0.0


def _link_heuristic_baseline(
    dataset_name: str,
    method: str,  # "cn", "aa", "ra"
    k: int = 50,
    split: str = "valid",
) -> dict:
    """Structural link prediction baselines (common neighbors, Adamic-Adar, RA).

    Uses networkx for graph statistics. ogbl-collab is large (~235K nodes,
    1.3M edges) — expect this to run several minutes on the full dataset.
    """
    import networkx as nx
    from .dataset import load_ogbl

    dataset, edge_split = load_ogbl(dataset_name)
    data = dataset[0]

    # Build undirected networkx graph from training edges
    src = data.edge_index[0].numpy()
    dst = data.edge_index[1].numpy()
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    G.add_edges_from(zip(src.tolist(), dst.tolist()))
    print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    pos_edges = edge_split[split]["edge"].numpy()  # [num_pos, 2]
    if "edge_neg" in edge_split.get(split, {}):
        neg_edges = edge_split[split]["edge_neg"].numpy()
    else:
        rng = np.random.default_rng(42)
        neg_edges = rng.integers(0, data.num_nodes, size=pos_edges.shape)

    print(f"  Scoring {len(pos_edges)} positive and {len(neg_edges)} negative edges...")

    _heuristic_fns = {
        "cn": nx.common_neighbors,
        "aa": lambda G, u, v: next(iter(nx.adamic_adar_index(G, [(u, v)])))[2],
        "ra": lambda G, u, v: next(iter(nx.resource_allocation_index(G, [(u, v)])))[2],
    }

    if method in ("aa", "ra"):
        # Batch API for these is faster
        batch_fn = nx.adamic_adar_index if method == "aa" else nx.resource_allocation_index

        def _score(edges: np.ndarray) -> np.ndarray:
            pairs = [(int(u), int(v)) for u, v in edges]
            return np.array([s for _, _, s in batch_fn(G, pairs)])
    else:
        def _score(edges: np.ndarray) -> np.ndarray:
            return np.array([len(list(nx.common_neighbors(G, int(u), int(v)))) for u, v in edges])

    pos_scores = _score(pos_edges)
    neg_scores = _score(neg_edges)

    hits = _hits_at_k(pos_scores, neg_scores, k)
    return {"method": method, "split": split, f"hits_at_{k}": hits}


def link_cn_baseline(dataset_name: str = "ogbl-collab", k: int = 50, split: str = "valid") -> dict:
    """Common neighbors link prediction heuristic."""
    return _link_heuristic_baseline(dataset_name, "cn", k, split)


def link_aa_baseline(dataset_name: str = "ogbl-collab", k: int = 50, split: str = "valid") -> dict:
    """Adamic-Adar link prediction heuristic."""
    return _link_heuristic_baseline(dataset_name, "aa", k, split)


def link_ra_baseline(dataset_name: str = "ogbl-collab", k: int = 50, split: str = "valid") -> dict:
    """Resource Allocation link prediction heuristic (often beats Adamic-Adar)."""
    return _link_heuristic_baseline(dataset_name, "ra", k, split)


def node2vec_dot_baseline(
    dataset_name: str = "ogbl-collab",
    embedding_dim: int = 128,
    walk_length: int = 20,
    context_size: int = 10,
    walks_per_node: int = 10,
    epochs: int = 50,
    k: int = 50,
    seed: int = 42,
) -> dict:
    """Node2Vec embeddings + dot-product scoring for link prediction.

    Structure-only learned baseline.  Captures multi-hop structural patterns
    via random walks — typically stronger than CN/AA/RA on dense graphs.
    The gap between Node2Vec and GNN measures the benefit of end-to-end
    feature-aware training for link prediction.
    """
    import torch
    from .dataset import load_ogbl

    try:
        from torch_geometric.nn import Node2Vec
    except ImportError as exc:
        raise SystemExit("Node2Vec requires torch_geometric") from exc

    dataset, split_dict = load_ogbl(dataset_name)
    data = dataset[0]
    torch.manual_seed(seed)

    model = Node2Vec(
        data.edge_index,
        embedding_dim=embedding_dim,
        walk_length=walk_length,
        context_size=context_size,
        walks_per_node=walks_per_node,
        num_nodes=data.num_nodes,
        sparse=True,
    )
    loader = model.loader(batch_size=512, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.01)

    print(f"  Training Node2Vec on {dataset_name} ({data.num_nodes} nodes, {epochs} epochs)...")
    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw, neg_rw)
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 10 == 0:
            print(f"    Epoch {epoch:2d} | Loss: {total / len(loader):.4f}")

    model.eval()
    with torch.no_grad():
        emb = model()

    def _hits(pos_edges, neg_edges):
        ps = (emb[pos_edges[0]] * emb[pos_edges[1]]).sum(dim=-1)
        ns = (emb[neg_edges[0]] * emb[neg_edges[1]]).sum(dim=-1)
        # Batch-safe rank computation
        n_pos = ps.numel()
        chunk = max(1, 10_000_000 // max(ns.numel(), 1))
        ranks = torch.zeros(n_pos, dtype=torch.long)
        for i in range(0, n_pos, chunk):
            ps_i = ps[i : i + chunk]
            ranks[i : i + chunk] = (ns.unsqueeze(0) >= ps_i.unsqueeze(1)).sum(dim=1) + 1
        return float((ranks <= k).float().mean().item())

    val_pos = split_dict["valid"]["edge"].t()
    test_pos = split_dict["test"]["edge"].t()
    if "edge_neg" in split_dict.get("valid", {}):
        val_neg = split_dict["valid"]["edge_neg"].t()
        test_neg = split_dict["test"]["edge_neg"].t()
    else:
        g = torch.Generator().manual_seed(seed)
        val_neg = torch.stack([
            torch.randint(0, data.num_nodes, (val_pos.size(1),), generator=g),
            torch.randint(0, data.num_nodes, (val_pos.size(1),), generator=g),
        ])
        test_neg = torch.stack([
            torch.randint(0, data.num_nodes, (test_pos.size(1),), generator=g),
            torch.randint(0, data.num_nodes, (test_pos.size(1),), generator=g),
        ])

    return {
        f"val_hits_at_{k}": _hits(val_pos, val_neg),
        f"test_hits_at_{k}": _hits(test_pos, test_neg),
    }


_LINK_METHODS = {
    "link-cn": link_cn_baseline,
    "link-aa": link_aa_baseline,
    "link-ra": link_ra_baseline,
    "link-node2vec": node2vec_dot_baseline,
}


# ---------------------------------------------------------------------------
# Anomaly detection baselines (features only, no graph structure)
# ---------------------------------------------------------------------------


def _anomaly_features_baseline(
    dataset_name: str,
    method: str,  # "isoforest", "lof"
    seed: int = 42,
) -> dict:
    """Feature-only anomaly detection (ignores graph structure).

    If GNN-based anomaly detection doesn't beat this, the graph structure
    isn't contributing useful signal for the anomaly scoring task.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    from .dataset import load_elliptic, load_pygod_dataset

    if dataset_name == "elliptic":
        dataset = load_elliptic()
        data = dataset[0]
    elif dataset_name in ("yelpchi", "amazon"):
        data = load_pygod_dataset(dataset_name)
    else:
        raise SystemExit(f"Unsupported anomaly dataset: {dataset_name!r}")

    if data.x is None:
        raise SystemExit(f"Dataset {dataset_name!r} has no node features — cannot run feature baseline")

    X = data.x.float().numpy()
    y = data.y.numpy().ravel()
    # Elliptic uses label=2 for "unknown" nodes — exclude them
    known_mask = y != 2
    X_known, y_known = X[known_mask], y[known_mask]

    if method == "isoforest":
        from sklearn.ensemble import IsolationForest
        clf = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
        clf.fit(X_known)
        scores = -clf.score_samples(X_known)  # higher = more anomalous
    else:  # "lof"
        from sklearn.neighbors import LocalOutlierFactor
        clf = LocalOutlierFactor(n_neighbors=20, novelty=False, n_jobs=-1)
        clf.fit(X_known)
        scores = -clf.negative_outlier_factor_  # higher = more anomalous

    auroc = roc_auc_score(y_known, scores)
    ap = average_precision_score(y_known, scores)
    return {"method": method, "auroc": auroc, "ap": ap, "anomaly_ratio": float(y_known.mean())}


def anomaly_isoforest_baseline(dataset_name: str = "elliptic", seed: int = 42) -> dict:
    """Isolation Forest on raw node features (structure-free anomaly baseline)."""
    return _anomaly_features_baseline(dataset_name, "isoforest", seed)


def anomaly_lof_baseline(dataset_name: str = "elliptic", seed: int = 42) -> dict:
    """Local Outlier Factor on raw node features (structure-free anomaly baseline)."""
    return _anomaly_features_baseline(dataset_name, "lof", seed)


_ANOMALY_METHODS = {
    "anomaly-isoforest": anomaly_isoforest_baseline,
    "anomaly-lof": anomaly_lof_baseline,
}

_ALL_METHODS: dict = {
    **_GRAPH_METHODS,
    **_NODE_METHODS,
    **_REG_METHODS,
    **_EDGE_METHODS,
    **_LINK_METHODS,
    **_ANOMALY_METHODS,
}


def main() -> None:
    p = argparse.ArgumentParser(description="Classical baselines for graph/node/regression/edge tasks")
    p.add_argument("--method", required=True, choices=list(_ALL_METHODS), help="Baseline method")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--source", default="planetoid", choices=["planetoid", "ogbn"],
                   help="Dataset source (node classification only)")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-features", action="store_true", help="Disable node features (graph-stats-rf only)")
    p.add_argument("--hits-k", type=int, default=50, help="K for Hits@K (link prediction baselines)")
    p.add_argument("--split", default="valid", choices=["valid", "test"],
                   help="Which split to evaluate (link prediction baselines)")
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
        if "val_acc" in result:
            print(f"  Val Acc:  {result['val_acc'] * 100:.1f}%")
            print(f"  Test Acc: {result['test_acc'] * 100:.1f}%")

    elif args.method in _REG_METHODS:
        fn = _REG_METHODS[args.method]
        result = fn(dataset_name=args.dataset, seed=args.seed)
        print(f"  Val MAE:  {result['val_mae']:.4f}")
        print(f"  Test MAE: {result['test_mae']:.4f}")

    elif args.method in _EDGE_METHODS:
        fn = _EDGE_METHODS[args.method]
        result = fn(dataset_name=args.dataset)
        print(f"  Val MAE:  {result['val_mae']:.4f}")
        print(f"  Test MAE: {result['test_mae']:.4f}")

    elif args.method in _LINK_METHODS:
        fn = _LINK_METHODS[args.method]
        result = fn(dataset_name=args.dataset, k=args.hits_k, split=args.split)
        print(f"  Hits@{args.hits_k}: {result[f'hits_at_{args.hits_k}']:.4f}")

    else:  # anomaly methods
        fn = _ANOMALY_METHODS[args.method]
        result = fn(dataset_name=args.dataset, seed=args.seed)
        print(f"  AUROC: {result['auroc']:.4f}")
        print(f"  AP:    {result['ap']:.4f}")
        print(f"  (Random AP baseline: {result['anomaly_ratio']:.4f})")


if __name__ == "__main__":
    main()
