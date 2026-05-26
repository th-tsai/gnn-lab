"""Link prediction task — ``uv run main.py train-link``.

Predict whether an edge exists between two nodes.  Negative sampling
strategy matters more than GNN architecture choice.

Supported datasets
------------------
ogbl-collab:  Collaboration network. Nodes = authors, edges = co-authorship.
              Canonical OGB split. Metric: Hits@50.
ogbl-ddi:     Drug-drug interaction network (no node features; degree used).
              Canonical OGB split. Metric: Hits@20.

Architecture
------------
GNN runs with ``output_level="edge"`` to return raw node embeddings.
Edge scores are dot products of endpoint embeddings:

    score(u, v) = node_emb[u] · node_emb[v]

Training uses BCE loss over positive edges + random negative edges sampled
each epoch.  Val/test evaluation uses OGB-provided negative edges when
available, otherwise random negatives.

Usage
-----
    uv run main.py train-link --dataset ogbl-collab --model sage --epochs 100
    uv run main.py train-link --dataset ogbl-ddi --model gin --epochs 200
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from ..dataset import load_ogbl
from ..model import get_model
from ..train import evaluate_link, train_epoch_link

_HITS_K_DEFAULT = {"ogbl-collab": 50, "ogbl-ddi": 20}


def _make_neg_edges(num_nodes: int, num_neg: int, device: torch.device) -> torch.Tensor:
    """Sample random negative edges (no deduplication — fast enough for training)."""
    return torch.stack([
        torch.randint(0, num_nodes, (num_neg,), device=device),
        torch.randint(0, num_nodes, (num_neg,), device=device),
    ], dim=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN link prediction")
    p.add_argument("--dataset", default="ogbl-collab", choices=["ogbl-collab", "ogbl-ddi"])
    p.add_argument("--model", default="sage", choices=["gin", "gcn", "sage", "gat"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--neg-ratio", type=int, default=1, metavar="N",
                   help="Negative edges sampled per positive edge per epoch")
    p.add_argument("--grad-clip", type=float, default=1.0, metavar="NORM")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--hits-k", type=int, default=None,
                   help="K for Hits@K metric (default: 50 for ogbl-collab, 20 for ogbl-ddi)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--jk", default="last", choices=["last", "cat", "max"])
    p.add_argument("--save-dir", default=None, metavar="DIR")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    k = args.hits_k or _HITS_K_DEFAULT.get(args.dataset, 50)
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset} | Model: {args.model} | Hits@{k}")

    dataset, split_dict = load_ogbl(args.dataset, root=f"{args.data_root}/ogb")
    data = dataset[0]

    # ogbl-ddi has no node features — use one-hot degree as surrogate
    if data.x is None:
        from torch_geometric.utils import degree as pyg_degree
        deg = pyg_degree(data.edge_index[0], num_nodes=data.num_nodes).long()
        max_deg = int(deg.max().item())
        one_hot = torch.zeros(data.num_nodes, max_deg + 1)
        one_hot.scatter_(1, deg.unsqueeze(1), 1.0)
        data.x = one_hot
        print(f"  No node features — using one-hot degree ({max_deg + 1}-dim)")

    in_channels = data.x.size(1)
    print(f"  Nodes: {data.num_nodes} | Edges: {data.num_edges} | Features: {in_channels}")

    # output_level="edge" returns raw node embeddings (no classification head)
    model = get_model(
        args.model,
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=1,  # unused with output_level="edge"
        dropout=args.dropout,
        jk=args.jk,
        output_level="edge",
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {args.model.upper()} | Params: {n_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, fused=(device.type == "cuda")
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-6
    )

    # Edge tensors — [num_edges, 2] in OGB; transpose to [2, num_edges]
    train_pos = split_dict["train"]["edge"].t().contiguous()
    val_pos = split_dict["valid"]["edge"].t().contiguous()
    test_pos = split_dict["test"]["edge"].t().contiguous()

    # OGB provides fixed negatives for val/test in most datasets
    if "edge_neg" in split_dict.get("valid", {}):
        val_neg = split_dict["valid"]["edge_neg"].t().contiguous()
        test_neg = split_dict["test"]["edge_neg"].t().contiguous()
    else:
        val_neg = _make_neg_edges(data.num_nodes, val_pos.size(1), device=torch.device("cpu"))
        test_neg = _make_neg_edges(data.num_nodes, test_pos.size(1), device=torch.device("cpu"))

    train_edge_index = data.edge_index  # full graph for message passing

    save_path: Path | None = None
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(args.save_dir) / f"{args.dataset}_{args.model}_linkpred_best.pt"

    best_val_hits = -math.inf
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        # Sample new negatives each epoch
        neg_edges = _make_neg_edges(
            data.num_nodes, train_pos.size(1) * args.neg_ratio, device=torch.device("cpu")
        )
        edge_label_index = torch.cat([train_pos, neg_edges], dim=1)
        edge_labels = torch.cat([
            torch.ones(train_pos.size(1)),
            torch.zeros(neg_edges.size(1)),
        ])

        loss = train_epoch_link(
            model, data, train_edge_index,
            edge_label_index, edge_labels,
            optimizer, device, grad_clip=args.grad_clip,
        )
        val_metrics = evaluate_link(
            model, data, train_edge_index, val_pos, val_neg, device, k=k
        )
        val_hits = val_metrics["hits_at_k"]
        scheduler.step(val_hits)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Val Hits@{k}: {val_hits:.4f}")

        if val_hits > best_val_hits:
            best_val_hits = val_hits
            patience_counter = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if args.patience > 0 and patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    print(f"\nBest Val Hits@{k}: {best_val_hits:.4f}")

    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))

    test_metrics = evaluate_link(
        model, data, train_edge_index, test_pos, test_neg, device, k=k
    )
    print(f"Test Hits@{k}: {test_metrics['hits_at_k']:.4f} | MRR: {test_metrics['mrr']:.4f}")


if __name__ == "__main__":
    main()
