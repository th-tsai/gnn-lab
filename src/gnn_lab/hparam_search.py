"""Hyperparameter search with Optuna.

Tunes hidden_channels, num_layers, dropout, and lr for a single
dataset/model combination using 3-fold CV (fast) or 10-fold (thorough).

Install Optuna first::

    uv add optuna

Usage::

    uv run main.py hparam                          # GIN on MUTAG, 50 trials
    uv run main.py hparam --model gcn --dataset PROTEINS --n-trials 100
    uv run main.py hparam --folds 10 --epochs 100  # full CV, slower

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

from .baselines import feature_mlp_cv, graph2vec_cv, graph_stats_rf_cv
from .dataset import get_kfold_loaders, load_dataset
from .model import get_model
from .train import evaluate, train_epoch
from .wl_kernel import wl_feature_vectors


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


_CLASSICAL_MODELS = ("wl-svm", "graph-stats-rf", "feature-mlp", "graph2vec")


def objective_wl_svm(
    trial: optuna.Trial,
    dataset_name: str,
    folds: int,
) -> float:
    h = trial.suggest_int("h", 2, 6)
    C = trial.suggest_float("C", 0.1, 100.0, log=True)
    kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
    gamma_type = trial.suggest_categorical("gamma_type", ["scale", "auto", "1e-3", "1e-2", "1e-1"])
    gamma = gamma_type if gamma_type in ("scale", "auto") else float(gamma_type)

    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC

    dataset = load_dataset(dataset_name)
    X = wl_feature_vectors(dataset, h=h)
    labels = np.array([int(d.y) for d in dataset])

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    accs = []
    for train_idx, test_idx in skf.split(X, labels):
        clf = SVC(C=C, kernel=kernel, gamma=gamma)
        clf.fit(X[train_idx], labels[train_idx])
        accs.append(clf.score(X[test_idx], labels[test_idx]))
    return float(np.mean(accs))


def objective_graph_stats_rf(
    trial: optuna.Trial,
    dataset_name: str,
    folds: int,
) -> float:
    n_estimators = trial.suggest_categorical("n_estimators", [100, 300, 500, 1000])
    max_depth = trial.suggest_categorical("max_depth", [None, 5, 10, 20])
    min_samples_split = trial.suggest_categorical("min_samples_split", [2, 5, 10])
    max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
    hparams = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "max_features": max_features,
    }
    mean, _, _ = graph_stats_rf_cv(dataset_name, k=folds, hparams=hparams)
    return mean


def objective_feature_mlp(
    trial: optuna.Trial,
    dataset_name: str,
    folds: int,
) -> float:
    hidden = trial.suggest_categorical("hidden", [32, 64, 128, 256])
    n_layers = trial.suggest_int("n_layers", 1, 3)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    # dropout not supported directly in sklearn MLPClassifier via constructor param here,
    # but we pass it as a hparam for future use
    hparams = {
        "hidden": tuple([hidden] * n_layers),
        "lr": lr,
        "max_iter": 300,
    }
    mean, _, _ = feature_mlp_cv(dataset_name, k=folds, hparams=hparams)
    return mean


def objective_graph2vec(
    trial: optuna.Trial,
    dataset_name: str,
    folds: int,
) -> float:
    dimensions = trial.suggest_categorical("dimensions", [64, 128, 256])
    wl_iterations = trial.suggest_int("wl_iterations", 1, 6)
    C = trial.suggest_float("C", 0.1, 100.0, log=True)
    hparams = {"dimensions": dimensions, "wl_iterations": wl_iterations, "C": C}
    mean, _, _ = graph2vec_cv(dataset_name, k=folds, hparams=hparams)
    return mean


def main() -> None:
    p = argparse.ArgumentParser(description="Optuna hyperparameter search")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--model", default="gin",
                   choices=["gin", "gine", "gcn", "sage", "gat", "wl-svm", "graph-stats-rf", "feature-mlp", "graph2vec"])
    p.add_argument("--n-trials", type=int, default=50)
    p.add_argument("--epochs", type=int, default=50, help="Epochs per fold (keep low for speed)")
    p.add_argument("--folds", type=int, default=3, help="CV folds per trial")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    print(f"Dataset: {args.dataset}  |  Model: {args.model.upper()}")
    print(f"Trials: {args.n_trials}  |  Folds/trial: {args.folds}\n")

    if args.model in _CLASSICAL_MODELS:
        _classical_obj = {
            "wl-svm": objective_wl_svm,
            "graph-stats-rf": objective_graph_stats_rf,
            "feature-mlp": objective_feature_mlp,
            "graph2vec": objective_graph2vec,
        }[args.model]
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda t: _classical_obj(t, args.dataset, args.folds),
            n_trials=args.n_trials,
            show_progress_bar=True,
        )
    else:
        device = (
            torch.device(args.device)
            if args.device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Device: {device}")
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
