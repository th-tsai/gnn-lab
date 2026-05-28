"""Graph classification — ``python main.py train``."""
from __future__ import annotations

import argparse

import torch
import yaml

from .dataset import get_simple_loaders, load_dataset
from .model import get_model
from .train import evaluate, evaluate_metrics, train_epoch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN graph classification")
    p.add_argument("--config", metavar="FILE", help="YAML config file (CLI args override)")
    p.add_argument("--dataset", default="MUTAG", help="TUDataset name")
    p.add_argument("--model", default="gin", choices=["gin", "gine", "gcn", "sage", "gat"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    args = p.parse_args()

    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        for key, val in cfg.items():
            dest = key.replace("-", "_")
            if hasattr(args, dest) and getattr(args, dest) == p.get_default(dest):
                setattr(args, dest, val)

    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading {args.dataset}...")
    dataset = load_dataset(args.dataset, root=args.data_root)
    train_loader, val_loader, test_loader = get_simple_loaders(
        dataset, batch_size=args.batch_size, seed=args.seed,
        num_workers=4 if device.type == "cuda" else 0,
        pin_memory=device.type == "cuda",
    )
    print(f"  Graphs: {len(dataset)}  |  Features: {dataset.num_node_features}  |  Classes: {dataset.num_classes}")

    edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0
    if args.model == "gine" and edge_dim == 0:
        raise SystemExit(f"GINE requires edge features but {args.dataset} has none.")

    model = get_model(
        args.model,
        in_channels=dataset.num_node_features,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=dataset.num_classes,
        dropout=args.dropout,
        edge_dim=edge_dim,
    ).to(device)
    print(f"  Model: {args.model.upper()}  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step(val_loss)
        best_val_acc = max(best_val_acc, val_acc)
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss {loss:.4f} | Train {train_acc:.3f} | Val {val_acc:.3f}")

    print(f"\nBest Val: {best_val_acc:.3f}")
    metrics = evaluate_metrics(model, test_loader, device)
    print(f"Test Acc: {metrics['acc']:.3f}  |  F1: {metrics['f1']:.3f}")
    print(metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
