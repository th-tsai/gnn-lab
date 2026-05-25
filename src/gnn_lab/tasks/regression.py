"""Graph regression training — ``uv run main.py train-reg``.

Supported datasets
------------------
ZINC (subset):    12k molecular graphs; target = penalized logP.
                  Node features: atom type (one-hot, 28 dims).
                  Edge features: bond type (one-hot, 4 dims).
QM9:              130k molecules; 19 quantum chemistry targets.
                  Use ``--target N`` (0–18) to select the property.
                  Common: 7 = U0 (internal energy at 0K, eV).
ogbg-molesol:     OGB molecular solubility dataset (~1128 graphs).
ogbg-molfreesolv: OGB hydration free energy (~642 graphs).

Usage
-----
    # ZINC subset (standard benchmark — reports MAE)
    uv run main.py train-reg --dataset zinc --model gin --epochs 300

    # QM9 target 7 (U0, internal energy)
    uv run main.py train-reg --dataset qm9 --target 7 --model gin

    # OGB molecular regression
    uv run main.py train-reg --dataset ogbg-molesol --source ogb --model gin
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from ..dataset import get_simple_loaders, load_ogb_regression, load_qm9, load_zinc
from ..model import get_model
from ..train import evaluate_regression, train_epoch_regression


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN graph regression")
    p.add_argument(
        "--dataset", default="zinc",
        help="Dataset: zinc | qm9 | ogbg-molesol | ogbg-molfreesolv | ogbg-molesol",
    )
    p.add_argument(
        "--source", default="builtin",
        choices=["builtin", "ogb"],
        help="builtin = torch_geometric built-in (zinc/qm9), ogb = OGB datasets",
    )
    p.add_argument("--target", type=int, default=None,
                   help="Target index for multi-target datasets (QM9: 0–18)")
    p.add_argument("--model", default="gin", choices=["gin", "gine", "gcn", "sage", "gat"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Dropout (0.0 recommended for regression)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--pooling", default="sum", choices=["sum", "mean", "max"])
    p.add_argument("--jk", default="last", choices=["last", "cat", "max"])
    p.add_argument("--grad-clip", type=float, default=1.0, metavar="NORM")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--save-dir", default=None, metavar="DIR")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Device: {device}")
    print(f"Loading {args.dataset}...")

    num_workers = 4 if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"

    if args.source == "ogb":
        dataset, split_dict = load_ogb_regression(args.dataset, root=f"{args.data_root}/ogb")
        train_loader = DataLoader(dataset[split_dict["train"]], batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
        val_loader = DataLoader(dataset[split_dict["valid"]], batch_size=args.batch_size, num_workers=num_workers, pin_memory=pin_memory)
        test_loader = DataLoader(dataset[split_dict["test"]], batch_size=args.batch_size, num_workers=num_workers, pin_memory=pin_memory)
        num_features = dataset.num_node_features
        edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0
        target_idx = None
    elif args.dataset.lower() == "qm9":
        dataset = load_qm9(root=f"{args.data_root}/qm9")
        train_loader, val_loader, test_loader = get_simple_loaders(
            dataset, batch_size=args.batch_size, seed=args.seed,
            num_workers=num_workers, pin_memory=pin_memory,
        )
        num_features = dataset.num_node_features
        edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0
        target_idx = args.target if args.target is not None else 7
        print(f"  QM9 target index: {target_idx}")
    else:  # zinc (default)
        train_d, val_d, test_d = load_zinc(root=f"{args.data_root}/zinc")
        train_loader = DataLoader(train_d, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
        val_loader = DataLoader(val_d, batch_size=args.batch_size, num_workers=num_workers, pin_memory=pin_memory)
        test_loader = DataLoader(test_d, batch_size=args.batch_size, num_workers=num_workers, pin_memory=pin_memory)
        num_features = train_d.num_node_features
        edge_dim = train_d.num_edge_features if hasattr(train_d, "num_edge_features") else 0
        target_idx = None

    print(f"  Node features: {num_features}  |  Edge features: {edge_dim}")

    model = get_model(
        args.model,
        in_channels=num_features,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=1,  # scalar output for regression
        dropout=args.dropout,
        pooling=args.pooling,
        jk=args.jk,
        edge_dim=edge_dim,
        output_level="graph",
    ).to(device)
    print(f"  Model: {args.model.upper()}  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-6)

    save_path: Path | None = None
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(args.save_dir) / f"{args.dataset}_{args.model}_reg_best.pt"

    best_val_mae = math.inf
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch_regression(model, train_loader, optimizer, device, args.grad_clip, target_idx)
        val_mae, val_rmse = evaluate_regression(model, val_loader, device, target_idx)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | MSE {loss:.4f} | Val MAE {val_mae:.4f} | Val RMSE {val_rmse:.4f}")

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest Val MAE: {best_val_mae:.4f}")

    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device))
    test_mae, test_rmse = evaluate_regression(model, test_loader, device, target_idx)
    print(f"Test MAE: {test_mae:.4f}  |  Test RMSE: {test_rmse:.4f}")


if __name__ == "__main__":
    main()
