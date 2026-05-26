"""Graph embedding task (standalone) — ``uv run main.py graph-emb``.

Train Graph2Vec to produce unsupervised whole-graph embeddings, then
evaluate downstream accuracy via SVC and visualize with t-SNE.

Embeddings are saved to ``result/embeddings/<dataset>_graph2vec.npy``.
t-SNE visualization saved to ``result/embeddings/<dataset>_graph2vec_tsne.png``.

Downstream accuracy should match ``baseline graph2vec`` results from Phase 5;
any discrepancy indicates a difference in hyperparameters.

Graph2Vec (Narayanan et al., 2017) learns graph embeddings from rooted
WL subtree patterns, using Doc2Vec-style skip-gram training.  It discards
continuous node features — only node degree (or discrete labels) are used
as initial WL labels.  For datasets with rich one-hot features (MUTAG, NCI1),
expect Graph2Vec to trail WL-SVM because it throws away the feature signal.

Requires: ``uv add karateclub``

Usage
-----
    uv run main.py graph-emb --dataset MUTAG
    uv run main.py graph-emb --dataset NCI1 --dimensions 128 --wl-iterations 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_score, StratifiedKFold
from torch_geometric.utils import to_networkx

from ..dataset import load_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Graph2Vec standalone embedding task")
    p.add_argument("--dataset", default="MUTAG",
                   choices=["MUTAG", "PROTEINS", "IMDB-BINARY", "ENZYMES", "NCI1"])
    p.add_argument("--dimensions", type=int, default=128)
    p.add_argument("--wl-iterations", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--folds", type=int, default=10,
                   help="Folds for downstream cross-validation")
    p.add_argument("--svc-c", type=float, default=1.0,
                   help="SVC regularization parameter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="result/embeddings")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    try:
        from karateclub import Graph2Vec
    except ImportError as exc:
        raise SystemExit(
            "karateclub not found — install with: uv add karateclub"
        ) from exc

    print(f"Loading {args.dataset}...")
    dataset = load_dataset(args.dataset)
    labels = np.array([int(d.y) for d in dataset])
    graphs_nx = [
        to_networkx(d, node_attrs=["x"] if d.x is not None else [])
        for d in dataset
    ]
    print(f"  Graphs: {len(dataset)} | Classes: {len(np.unique(labels))}")

    print(f"  Training Graph2Vec "
          f"(dim={args.dimensions}, wl_iter={args.wl_iterations})...")
    model = Graph2Vec(
        wl_iterations=args.wl_iterations,
        dimensions=args.dimensions,
        workers=args.workers,
        seed=args.seed,
    )
    model.fit(graphs_nx)
    X = model.get_embedding()  # [n_graphs, dimensions]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / f"{args.dataset.lower()}_graph2vec.npy"
    np.save(emb_path, X)
    print(f"\nEmbeddings saved: {emb_path} (shape: {X.shape})")

    # Downstream evaluation: SVC with stratified k-fold CV
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    clf = SVC(kernel="rbf", C=args.svc_c, random_state=args.seed)
    cv_accs = cross_val_score(clf, X, labels, cv=skf, scoring="accuracy")
    print(f"Downstream SVC {args.folds}-fold CV: "
          f"{cv_accs.mean() * 100:.1f} ± {cv_accs.std() * 100:.1f}%")
    print(f"  Fold accs: {[f'{a * 100:.1f}' for a in cv_accs]}")

    # t-SNE visualization
    print("  Computing t-SNE projection...")
    tsne = TSNE(n_components=2, random_state=args.seed, perplexity=min(30, len(X) - 1))
    X_2d = tsne.fit_transform(X)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_classes = len(np.unique(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))  # type: ignore[attr-defined]
        fig, ax = plt.subplots(figsize=(7, 7))
        for c in np.unique(labels):
            mask = labels == c
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[colors[c]], s=20, label=str(c))
        ax.legend(title="Class", markerscale=2, fontsize=9)
        ax.set_title(f"Graph2Vec t-SNE — {args.dataset}")
        ax.axis("off")
        tsne_path = out_dir / f"{args.dataset.lower()}_graph2vec_tsne.png"
        fig.savefig(tsne_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"t-SNE plot saved: {tsne_path}")
    except ImportError:
        print("matplotlib not available — skipping t-SNE plot")


if __name__ == "__main__":
    main()
