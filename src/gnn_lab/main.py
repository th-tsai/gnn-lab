from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import torch
import yaml

matplotlib.use("Agg")  # headless backend; must come before pyplot import
import matplotlib.pyplot as plt

from .dataset import get_simple_loaders, load_dataset
from .model import get_model
from .train import evaluate, evaluate_metrics, train_epoch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN graph classification on molecular datasets")
    p.add_argument("--config", metavar="FILE", help="YAML config (overrides CLI defaults)")
    p.add_argument("--dataset", default="MUTAG", help="TUDataset name")
    p.add_argument("--model", default="gin", choices=["gin", "gine", "gcn", "sage", "gat", "gat_paper"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None, help="Force device: cpu | cuda | cuda:N | mps")
    p.add_argument(
        "--pooling",
        default=None,
        choices=["sum", "mean", "max"],
        help="Graph readout pooling (default: sum for GIN/GINE, mean otherwise)",
    )
    p.add_argument(
        "--jk",
        default="last",
        choices=["last", "cat", "max"],
        help="Jumping Knowledge mode for GCN/SAGE/GAT",
    )
    p.add_argument("--heads", type=int, default=4, help="Attention heads (GAT only)")
    p.add_argument("--patience", type=int, default=0, help="Early stopping patience; 0 = disabled")
    p.add_argument("--amp", action="store_true", help="Enable mixed-precision training (CUDA only)")
    p.add_argument("--grad-clip", type=float, default=1.0, metavar="NORM", help="Max gradient norm (0 = disabled)")
    p.add_argument("--save-dir", default=None, metavar="DIR", help="Save best checkpoint here")
    p.add_argument("--plot-dir", default=None, metavar="DIR", help="Save loss/accuracy curve PNG here")
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (first run ~30s slower, subsequent faster)")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: 0 on CPU, 4 on CUDA)")
    args = p.parse_args()

    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        valid_dests = {a.dest for a in p._actions}
        unknown = {k for k in cfg if k.replace("-", "_") not in valid_dests}
        if unknown:
            print(f"Warning: unknown keys in config file (ignored): {unknown}")
        for key, val in cfg.items():
            dest = key.replace("-", "_")
            if hasattr(args, dest) and getattr(args, dest) == p.get_default(dest):
                setattr(args, dest, val)

    return args


def _save_plot(
    history: dict[str, list[float]],
    path: Path,
    dataset: str,
    model: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{dataset} {model.upper()} — Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{dataset} {model.upper()} — Accuracy")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    scaler = torch.amp.GradScaler() if args.amp and device.type == "cuda" else None

    run = None
    if args.wandb:
        try:
            import wandb

            run = wandb.init(project="gnn-graph-classification", config=vars(args))
        except ImportError:
            print("wandb not installed — run `uv add wandb` to enable logging")

    print(f"Device: {device}")
    print(f"Loading {args.dataset}...")
    dataset = load_dataset(args.dataset, root=args.data_root)
    num_workers = args.num_workers if args.num_workers is not None else (4 if device.type == "cuda" else 0)
    pin_memory = device.type == "cuda"
    train_loader, val_loader, test_loader = get_simple_loaders(
        dataset, batch_size=args.batch_size, seed=args.seed,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    print(
        f"  Graphs: {len(dataset)}  |  "
        f"Features: {dataset.num_node_features}  |  "
        f"Classes: {dataset.num_classes}"
    )

    edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0
    if args.model in ("gine",) and edge_dim == 0:
        raise SystemExit(
            f"Error: GINE requires edge features but {args.dataset} has none. "
            "Use a dataset with edge features (e.g. MUTAG) or switch to --model gin."
        )
    model = get_model(
        args.model,
        in_channels=dataset.num_node_features,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=dataset.num_classes,
        dropout=args.dropout,
        pooling=args.pooling,
        jk=args.jk,
        heads=args.heads,
        edge_dim=edge_dim,
    ).to(device)
    print(f"  Model: {args.model.upper()}  |  Params: {sum(p.numel() for p in model.parameters()):,}")

    if args.compile:
        model = torch.compile(model, mode="reduce-overhead")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        fused=(device.type == "cuda"),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-5
    )

    save_path: Path | None = None
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(args.save_dir) / f"{args.dataset}_{args.model}_best.pt"

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        loss, train_acc = train_epoch(model, train_loader, optimizer, device, scaler, args.grad_clip)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step(val_loss)

        history["train_loss"].append(loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if run is not None:
            run.log({"loss": loss, "train_acc": train_acc, "val_acc": val_acc})

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | Loss {loss:.4f} | "
                f"Train {train_acc:.3f} | Val {val_acc:.3f}"
            )

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (no val improvement for {args.patience} epochs)")
            break

    print(f"\nBest Val: {best_val_acc:.3f}")

    # Load best-val checkpoint then evaluate test set exactly once
    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device))
        print(f"Checkpoint saved to {save_path}")
    metrics = evaluate_metrics(model, test_loader, device)
    print(f"Test Acc: {metrics['acc']:.3f}  |  F1 (weighted): {metrics['f1']:.3f}")
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])

    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
        plot_path = Path(args.plot_dir) / f"{args.dataset}_{args.model}_curves.png"
        _save_plot(history, plot_path, args.dataset, args.model)
        print(f"Training curves saved to {plot_path}")

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
