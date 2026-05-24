"""Hyperparameter search with Optuna.

Tunes hidden_channels, num_layers, dropout, and lr for a single
dataset/model combination using 3-fold CV (fast) or 10-fold (thorough).

Install Optuna first::

    uv add optuna

Usage::

    uv run python hparam_search.py                          # GIN on MUTAG, 50 trials
    uv run python hparam_search.py --model gcn --dataset PROTEINS --n-trials 100
    uv run python hparam_search.py --folds 10 --epochs 100  # full CV, slower

The best hyperparameters are printed at the end and saved to
``hparam_results_{dataset}_{model}.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError as exc:
    raise SystemExit("optuna not found — install with: uv add optuna") from exc

from dataset import get_kfold_loaders, load_dataset
from model import get_model
from train import evaluate, train_epoch


def objective(
    trial: optuna.Trial,
    dataset_name: str,
    model_name: str,
    epochs: int,
    folds: int,
    device: torch.device,
) -> float:
    hidden = trial.suggest_categorical("hidden_channels", [32, 64, 128])
    layers = trial.suggest_int("num_layers", 2, 6)
    dropout = trial.suggest_float("dropout", 0.0, 0.7, step=0.1)
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    pooling = trial.suggest_categorical("pooling", ["sum", "mean", "max"])
    # GIN/GINE have fixed JK-concat — only suggest jk for models that support it
    jk = (
        trial.suggest_categorical("jk", ["last", "cat", "max"])
        if model_name not in ("gin", "gine")
        else "last"
    )

    dataset = load_dataset(dataset_name)
    edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0

    fold_accs = []
    for fold in range(folds):
        torch.manual_seed(42 + fold)
        train_loader, val_loader, _ = get_kfold_loaders(dataset, fold, k=folds)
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
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        best_val = 0.0
        for _ in range(epochs):
            train_epoch(model, train_loader, optimizer, device)
            _, val_acc = evaluate(model, val_loader, device)
            scheduler.step()
            best_val = max(best_val, val_acc)

        fold_accs.append(best_val)

        # Prune unpromising trials after the first fold
        trial.report(float(np.mean(fold_accs)), fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(fold_accs))


def main() -> None:
    p = argparse.ArgumentParser(description="Optuna hyperparameter search")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--model", default="gin", choices=["gin", "gine", "gcn", "sage", "gat"])
    p.add_argument("--n-trials", type=int, default=50)
    p.add_argument("--epochs", type=int, default=50, help="Epochs per fold (keep low for speed)")
    p.add_argument("--folds", type=int, default=3, help="CV folds per trial")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}  |  Dataset: {args.dataset}  |  Model: {args.model.upper()}")
    print(f"Trials: {args.n_trials}  |  Folds/trial: {args.folds}  |  Epochs/fold: {args.epochs}\n")

    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(
        lambda t: objective(t, args.dataset, args.model, args.epochs, args.folds, device),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\nBest val acc: {best.value:.3f}")
    print("Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    out_path = f"hparam_results_{args.dataset}_{args.model}.json"
    with open(out_path, "w") as f:
        json.dump({"best_val_acc": best.value, "params": best.params}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
