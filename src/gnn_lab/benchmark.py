"""10-fold stratified cross-validation benchmark across datasets and models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.datasets import TUDataset

from .dataset import get_kfold_loaders, load_dataset
from .model import get_model
from .train import evaluate, train_epoch


def run_fold(
    dataset: TUDataset,
    model_name: str,
    fold: int,
    *,
    hidden: int = 64,
    layers: int = 5,
    dropout: float = 0.5,
    lr: float = 0.01,
    epochs: int = 100,
    batch_size: int = 32,
    k: int = 10,
    seed: int = 42,
    pooling: str | None = None,
    jk: str = "last",
    grad_clip: float = 1.0,
    device: torch.device,
) -> float:
    torch.manual_seed(seed + fold)
    train_loader, val_loader, test_loader = get_kfold_loaders(
        dataset, fold, k=k, batch_size=batch_size, seed=seed
    )

    edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0
    model = get_model(
        model_name,
        in_channels=dataset.num_node_features,
        hidden_channels=hidden,
        num_layers=layers,
        num_classes=dataset.num_classes,
        dropout=dropout,
        pooling=pooling,
        jk=jk,
        edge_dim=edge_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-5
    )

    best_val_acc = 0.0
    best_state: dict | None = None
    for _ in range(epochs):
        train_epoch(model, train_loader, optimizer, device, grad_clip=grad_clip)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step(val_loss)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    _, test_acc = evaluate(model, test_loader, device)
    return test_acc


def run_cv(
    dataset_name: str,
    model_name: str,
    k: int = 10,
    epochs: int = 100,
    batch_size: int = 32,
    dropout: float = 0.5,
    seed: int = 42,
    pooling: str | None = None,
    jk: str = "last",
    grad_clip: float = 1.0,
    device: torch.device | None = None,
) -> tuple[float, float, list[float]]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(dataset_name)
    accs = []
    for fold in range(k):
        acc = run_fold(
            dataset,
            model_name,
            fold,
            k=k,
            epochs=epochs,
            batch_size=batch_size,
            dropout=dropout,
            seed=seed,
            pooling=pooling,
            jk=jk,
            grad_clip=grad_clip,
            device=device,
        )
        accs.append(acc)
        print(f"    fold {fold + 1:2d}/{k}  acc={acc:.3f}")
    return float(np.mean(accs)), float(np.std(accs)), accs


_DATASET_EPOCHS: dict[str, int] = {
    "MUTAG": 100,
    "PROTEINS": 100,
    "IMDB-BINARY": 100,
    "ENZYMES": 200,
    "NCI1": 300,
}


def print_table(results: dict, models: list[str]) -> None:
    col = 22
    header = f"{'Dataset':<14}" + "".join(f"  {m.upper():<{col}}" for m in models)
    sep = "=" * len(header)
    print(sep)
    print(header)
    print("-" * len(header))
    for ds, res in results.items():
        row = f"{ds:<14}"
        for m in models:
            if m in res:
                r = res[m]
                cell = f"{r['mean']:.1f} ± {r['std']:.1f}%"
            else:
                cell = "—"
            row += f"  {cell:<{col}}"
        print(row)
    print(sep)


def main() -> None:
    p = argparse.ArgumentParser(description="10-fold CV benchmark")
    p.add_argument("--datasets", nargs="+", default=["MUTAG", "PROTEINS", "IMDB-BINARY"])
    p.add_argument("--models", nargs="+", default=["gin", "gcn", "sage", "gat"])
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs (default: per-dataset; MUTAG/PROTEINS/IMDB=100, ENZYMES=200, NCI1=300)",
    )
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="Force device: cpu | cuda | cuda:N | mps")
    p.add_argument("--pooling", default=None, choices=["sum", "mean", "max"])
    p.add_argument("--jk", default="last", choices=["last", "cat", "max"])
    p.add_argument("--grad-clip", type=float, default=1.0, metavar="NORM", help="Max gradient norm (0 = disabled)")
    p.add_argument("--out", default="result/results.json")
    args = p.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Device: {device}\n")

    results: dict = {}
    for ds in args.datasets:
        results[ds] = {}
        dataset = load_dataset(ds)
        epochs = args.epochs if args.epochs is not None else _DATASET_EPOCHS.get(ds, 100)
        for mdl in args.models:
            if mdl == "gine" and dataset.num_edge_features == 0:
                print(f"=== {ds} | {mdl.upper()} === SKIPPED (no edge features)\n")
                continue
            print(f"=== {ds} | {mdl.upper()} === ({epochs} epochs)")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            mean, std, fold_accs = run_cv(
                ds,
                mdl,
                k=args.folds,
                epochs=epochs,
                batch_size=args.batch_size,
                dropout=args.dropout,
                seed=args.seed,
                pooling=args.pooling,
                jk=args.jk,
                grad_clip=args.grad_clip,
                device=device,
            )
            elapsed = time.time() - t0
            entry: dict = {
                "mean": round(mean * 100, 1),
                "std": round(std * 100, 1),
                "fold_accs": [round(a * 100, 2) for a in fold_accs],
                "wall_clock_s": round(elapsed, 1),
            }
            if device.type == "cuda":
                entry["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            results[ds][mdl] = entry
            print(f"  → {mean * 100:.1f} ± {std * 100:.1f}%  ({elapsed:.0f}s)\n")

    print_table(results, args.models)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
