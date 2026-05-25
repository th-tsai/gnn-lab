"""Edge regression training — ``uv run main.py train-edge-reg``.

Supported datasets
------------------
ogbl-collab:  OGB collaboration network.  Nodes = authors, edges = co-authorship.
              Edge weights = number of co-authored papers.
              The task is to predict edge weights on unseen edges.

Architecture
------------
The model runs with ``output_level="edge"``, which returns node embeddings
instead of class logits.  Edge predictions are computed as the dot product
of source and destination node embeddings:

    pred(u, v) = node_emb[u] · node_emb[v]

This is the simplest edge scoring function; bilinear scoring or MLP-based
scoring can be added for harder tasks.

Usage
-----
    uv run main.py train-edge-reg --dataset ogbl-collab --model sage
    uv run main.py train-edge-reg --dataset ogbl-collab --model gcn --layers 3
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ..dataset import load_ogbl_collab
from ..model import get_model
from ..train import evaluate_edge_reg, train_epoch_edge_reg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN edge regression")
    p.add_argument("--dataset", default="ogbl-collab", help="Edge regression dataset")
    p.add_argument("--model", default="sage", choices=["gin", "gcn", "sage", "gat"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1,
                   help="1 for single-graph datasets like ogbl-collab")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--jk", default="last", choices=["last", "cat", "max"])
    p.add_argument("--grad-clip", type=float, default=1.0, metavar="NORM")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--save-dir", default=None, metavar="DIR")
    return p.parse_args()


def _make_edge_reg_split(data: Data, edge_split: dict, device: torch.device) -> tuple[Data, Data, Data]:
    """Construct train/val/test Data objects from ogbl-collab edge split.

    Each split gets the full graph topology (for message passing) but only
    its own edges as regression targets.
    """
    # Full graph topology (all train edges for message passing)
    full_edge_index = data.edge_index
    x = data.x.float() if data.x is not None else None

    def _build(split_key: str) -> Data:
        edges = edge_split[split_key]
        ei = torch.stack([edges["edge"][:, 0], edges["edge"][:, 1]], dim=0)
        ew = edges["weight"].float().unsqueeze(-1)
        return Data(x=x, edge_index=full_edge_index, target_edge_index=ei, edge_attr=ew)

    train_d = _build("train")
    val_d = _build("valid")
    test_d = _build("test")
    return train_d, val_d, test_d


def _edge_pred_from_data(model: torch.nn.Module, data: Data, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Run model and compute edge-level predictions on ``data.target_edge_index``."""
    data = data.to(device)
    batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    node_emb = model(data.x, data.edge_index, batch)
    src, dst = data.target_edge_index
    preds = (node_emb[src] * node_emb[dst]).sum(dim=-1)
    targets = data.edge_attr.squeeze(-1)
    return preds, targets


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Device: {device}")
    print(f"Loading {args.dataset}...")

    if args.dataset == "ogbl-collab":
        dataset, edge_split = load_ogbl_collab(root=f"{args.data_root}/ogb")
        data = dataset[0]
        train_d, val_d, test_d = _make_edge_reg_split(data, edge_split, device)
        num_features = data.num_node_features
        print(f"  Nodes: {data.num_nodes}  |  Features: {num_features}")
        print(f"  Train edges: {train_d.target_edge_index.size(1)}  |  Val: {val_d.target_edge_index.size(1)}  |  Test: {test_d.target_edge_index.size(1)}")
    else:
        raise SystemExit(f"Unknown edge regression dataset: {args.dataset!r}. Supported: ogbl-collab")

    model = get_model(
        args.model,
        in_channels=num_features,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=1,  # unused for output_level="edge"
        dropout=args.dropout,
        jk=args.jk,
        output_level="edge",
    ).to(device)
    print(f"  Model: {args.model.upper()}  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6)

    save_path: Path | None = None
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(args.save_dir) / f"{args.dataset}_{args.model}_edgereg_best.pt"

    best_val_mae = math.inf
    patience_counter = 0

    import torch.nn.functional as F

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        preds, targets = _edge_pred_from_data(model, train_d, device)
        loss = F.mse_loss(preds, targets)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds, val_targets = _edge_pred_from_data(model, val_d, device)
            val_mae = F.l1_loss(val_preds, val_targets).item()
            val_rmse = F.mse_loss(val_preds, val_targets).item() ** 0.5

        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | MSE {loss.item():.4f} | Val MAE {val_mae:.4f} | Val RMSE {val_rmse:.4f}")

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest Val MAE: {best_val_mae:.4f}")

    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device))

    model.eval()
    with torch.no_grad():
        import torch.nn.functional as F
        test_preds, test_targets = _edge_pred_from_data(model, test_d, device)
        test_mae = F.l1_loss(test_preds, test_targets).item()
        test_rmse = F.mse_loss(test_preds, test_targets).item() ** 0.5

    print(f"Test MAE: {test_mae:.4f}  |  Test RMSE: {test_rmse:.4f}")


if __name__ == "__main__":
    main()
