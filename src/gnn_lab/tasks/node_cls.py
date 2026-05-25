"""Node classification training — ``uv run main.py train-node``.

Supported datasets
------------------
Transductive (single large graph with node masks):
  Cora, Citeseer, PubMed          -- classic citation networks
  ogbn-arxiv, ogbn-products       -- OGB large-scale node classification

Inductive (multiple graphs, GNNBenchmark):
  PATTERN, CLUSTER                -- synthetic node classification tasks

Usage
-----
    # Transductive — Cora with GCN (2 layers recommended, not 5)
    uv run main.py train-node --dataset Cora --model gcn --layers 2

    # Transductive — large-scale OGB
    uv run main.py train-node --dataset ogbn-arxiv --model sage --layers 3 --source ogbn

    # Inductive — GNNBenchmark
    uv run main.py train-node --dataset CLUSTER --model gin --source benchmark
"""
from __future__ import annotations

import argparse

import torch
from torch_geometric.loader import DataLoader

from ..dataset import load_benchmark_gnn, load_ogbn, load_planetoid
from ..model import get_model
from ..train import evaluate_node, train_epoch_node


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN node classification")
    p.add_argument(
        "--dataset", default="Cora",
        help="Dataset name: Cora | Citeseer | PubMed | ogbn-arxiv | CLUSTER | PATTERN",
    )
    p.add_argument(
        "--source", default="planetoid",
        choices=["planetoid", "ogbn", "benchmark"],
        help="Dataset source (default: planetoid)",
    )
    p.add_argument("--model", default="gcn", choices=["gin", "gcn", "sage", "gat", "gat_paper"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2,
                   help="2-3 layers recommended for node cls (avoids over-smoothing)")
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=1,
                   help="Batch size (1 for transductive single-graph datasets)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--jk", default="last", choices=["last", "cat", "max"])
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--grad-clip", type=float, default=1.0, metavar="NORM")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--save-dir", default=None, metavar="DIR")
    return p.parse_args()


def _build_ogbn_masks(data, split_dict: dict, device: torch.device):
    """Attach train/val/test masks from OGB split_dict to data object."""
    n = data.num_nodes
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[split_dict["train"].squeeze()] = True
    val_mask[split_dict["valid"].squeeze()] = True
    test_mask[split_dict["test"].squeeze()] = True
    data.train_mask = train_mask.to(device)
    data.val_mask = val_mask.to(device)
    data.test_mask = test_mask.to(device)
    return data


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Device: {device}")
    print(f"Loading {args.dataset} ({args.source})...")

    if args.source == "planetoid":
        dataset = load_planetoid(args.dataset, root=f"{args.data_root}/planetoid")
        num_classes = dataset.num_classes
        num_features = dataset.num_node_features
        loader = DataLoader(dataset, batch_size=1)
    elif args.source == "ogbn":
        dataset, split_dict = load_ogbn(args.dataset, root=f"{args.data_root}/ogb")
        data = dataset[0]
        data = _build_ogbn_masks(data, split_dict, device)
        dataset._data = data
        num_classes = dataset.num_classes
        num_features = dataset.num_node_features
        loader = DataLoader(dataset, batch_size=1)
    else:  # benchmark
        train_set = load_benchmark_gnn(args.dataset, split="train", root=f"{args.data_root}/benchmark")
        val_set = load_benchmark_gnn(args.dataset, split="val", root=f"{args.data_root}/benchmark")
        test_set = load_benchmark_gnn(args.dataset, split="test", root=f"{args.data_root}/benchmark")
        num_classes = train_set.num_classes
        num_features = train_set.num_node_features
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size)
        test_loader = DataLoader(test_set, batch_size=args.batch_size)
        loader = None  # handled per-split below

    print(f"  Features: {num_features}  |  Classes: {num_classes}")

    model = get_model(
        args.model,
        in_channels=num_features,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=num_classes,
        dropout=args.dropout,
        jk=args.jk,
        heads=args.heads,
        output_level="node",
    ).to(device)
    print(f"  Model: {args.model.upper()}  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-5)

    from pathlib import Path
    save_path: Path | None = None
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(args.save_dir) / f"{args.dataset}_{args.model}_node_best.pt"

    best_val_acc = 0.0
    patience_counter = 0

    _train_loader = loader if loader is not None else train_loader
    _val_loader = loader if loader is not None else val_loader
    _test_loader = loader if loader is not None else test_loader

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch_node(model, _train_loader, optimizer, device, args.grad_clip)
        val_loss, val_acc = evaluate_node(model, _val_loader, device, mask_attr="val_mask")
        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss {loss:.4f} | Val Acc {val_acc:.3f}")

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest Val Acc: {best_val_acc:.3f}")

    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device))
    _, test_acc = evaluate_node(model, _test_loader, device, mask_attr="test_mask")
    print(f"Test Acc: {test_acc:.3f}")


if __name__ == "__main__":
    main()
