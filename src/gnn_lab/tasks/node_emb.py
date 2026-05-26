"""Node embedding task (standalone) — ``uv run main.py node-emb``.

Train Node2Vec to produce unsupervised node embeddings, then evaluate
downstream accuracy via LogisticRegression and visualize with t-SNE.

Embeddings are saved to ``result/embeddings/<dataset>_node2vec.npy``.
t-SNE visualization saved to ``result/embeddings/<dataset>_node2vec_tsne.png``.

Downstream accuracy measures how well the unsupervised embeddings capture
the class structure — a proxy for embedding quality, not the task ceiling.

Usage
-----
    uv run main.py node-emb --dataset Cora
    uv run main.py node-emb --dataset Cora --walk-length 20 --context-size 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..dataset import load_planetoid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Node2Vec standalone embedding task")
    p.add_argument("--dataset", default="Cora", choices=["Cora", "CiteSeer", "PubMed"])
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--walk-length", type=int, default=20)
    p.add_argument("--context-size", type=int, default=10)
    p.add_argument("--walks-per-node", type=int, default=10)
    p.add_argument("--p", type=float, default=1.0, help="Return parameter")
    p.add_argument("--q", type=float, default=1.0, help="In-out parameter")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default="result/embeddings")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Loading {args.dataset}...")
    dataset = load_planetoid(args.dataset, root=f"{args.data_root}/planetoid")
    data = dataset[0]
    print(f"  Nodes: {data.num_nodes} | Edges: {data.num_edges} | Classes: {dataset.num_classes}")

    # Node2Vec from torch_geometric
    try:
        from torch_geometric.nn import Node2Vec
    except ImportError as exc:
        raise SystemExit(
            "Node2Vec requires torch_geometric — install with: uv add torch_geometric"
        ) from exc

    model = Node2Vec(
        data.edge_index,
        embedding_dim=args.embedding_dim,
        walk_length=args.walk_length,
        context_size=args.context_size,
        walks_per_node=args.walks_per_node,
        p=args.p,
        q=args.q,
        num_nodes=data.num_nodes,
        sparse=True,
    ).to(device)

    loader = model.loader(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=args.lr)

    print(f"  Training Node2Vec (dim={args.embedding_dim}, "
          f"walk={args.walk_length}, ctx={args.context_size})...")

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {total_loss / len(loader):.4f}")

    model.eval()
    with torch.no_grad():
        emb = model().cpu().numpy()  # [num_nodes, embedding_dim]

    # Save embeddings
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / f"{args.dataset.lower()}_node2vec.npy"
    np.save(emb_path, emb)
    print(f"\nEmbeddings saved: {emb_path} (shape: {emb.shape})")

    # Downstream evaluation: LogisticRegression on 80/20 split
    y = data.y.numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(emb)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=args.seed, stratify=y
    )
    clf = LogisticRegression(max_iter=1000, random_state=args.seed, C=1.0)
    clf.fit(X_train, y_train)
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    print(f"Downstream LogReg — Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

    # t-SNE visualization
    print("  Computing t-SNE projection (this may take a minute)...")
    tsne = TSNE(n_components=2, random_state=args.seed, perplexity=30, n_iter=1000)
    emb_2d = tsne.fit_transform(emb)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_classes = dataset.num_classes
        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))  # type: ignore[attr-defined]
        fig, ax = plt.subplots(figsize=(8, 8))
        for c in range(n_classes):
            mask = y == c
            ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], c=[colors[c]], s=6, label=str(c))
        ax.legend(title="Class", markerscale=3, fontsize=8)
        ax.set_title(f"Node2Vec t-SNE — {args.dataset}")
        ax.axis("off")
        tsne_path = out_dir / f"{args.dataset.lower()}_node2vec_tsne.png"
        fig.savefig(tsne_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"t-SNE plot saved: {tsne_path}")
    except ImportError:
        print("matplotlib not available — skipping t-SNE plot")


if __name__ == "__main__":
    main()
