"""Graph regression — ``python main.py train-reg``."""
from __future__ import annotations

import argparse

import torch
import yaml
from torch_geometric.data import DataLoader

from .dataset import load_qm9, load_zinc
from .model import get_model
from .train import evaluate_regression, train_epoch_regression

QM9_TARGET = 4  # HOMO-LUMO gap (eV)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN graph regression")
    p.add_argument("--config", metavar="FILE", help="YAML config file (CLI args override)")
    p.add_argument("--dataset", default="zinc", choices=["zinc", "qm9"])
    p.add_argument("--model", default="gin", choices=["gin", "gine", "gcn", "sage", "gat"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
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
    nw = 4 if device.type == "cuda" else 0
    pin = device.type == "cuda"

    print(f"Loading {args.dataset}...")
    target_idx: int | None = None
    if args.dataset == "zinc":
        train_d, val_d, test_d = load_zinc(root=f"{args.data_root}/zinc")
        in_channels = train_d.num_node_features
        edge_dim = train_d.num_edge_features if hasattr(train_d, "num_edge_features") else 0
    else:
        dataset = load_qm9(root=f"{args.data_root}/qm9")
        target_idx = QM9_TARGET
        n = len(dataset)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))
        train_d = dataset[idx[:n_train]]
        val_d = dataset[idx[n_train : n_train + n_val]]
        test_d = dataset[idx[n_train + n_val :]]
        in_channels = dataset.num_node_features
        edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0

    train_loader = DataLoader(train_d, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=pin)
    val_loader = DataLoader(val_d, batch_size=args.batch_size, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(test_d, batch_size=args.batch_size, num_workers=nw, pin_memory=pin)
    print(f"  Train: {len(train_d)}  |  Val: {len(val_d)}  |  Test: {len(test_d)}")

    if args.model == "gine" and edge_dim == 0:
        raise SystemExit(f"GINE requires edge features but {args.dataset} has none.")

    model = get_model(
        args.model,
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=1,
        dropout=args.dropout,
        pooling="sum",
        edge_dim=edge_dim,
    ).to(device)
    print(f"  Model: {args.model.upper()}  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)

    best_val_mae = float("inf")
    patience_counter = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch_regression(model, train_loader, optimizer, device, target_idx=target_idx)
        val_mae, val_rmse = evaluate_regression(model, val_loader, device, target_idx=target_idx)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 50:
                print(f"Early stopping at epoch {epoch}")
                break

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss {train_loss:.4f} | Val MAE {val_mae:.4f} | Val RMSE {val_rmse:.4f}")

    print(f"\nBest Val MAE: {best_val_mae:.4f}")
    test_mae, test_rmse = evaluate_regression(model, test_loader, device, target_idx=target_idx)
    print(f"Test MAE: {test_mae:.4f}  |  Test RMSE: {test_rmse:.4f}")


if __name__ == "__main__":
    main()
