"""Graph classification — uv run main.py train-graph-cls"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from .baselines import BaselineNotApplicable, run_cls_baseline
from .dataset import get_kfold_loaders, load_cls
from .model import get_model
from .train import evaluate, train_epoch

_CONFIG = "config/train-graph-cls.yaml"


def _run_gnn(
    model_name: str, dataset, cfg: dict, device: torch.device
) -> tuple[float, float]:
    """K-fold CV for one model. Returns (mean_acc, std_acc)."""
    pin = device.type == "cuda"
    edge_dim = getattr(dataset, "num_edge_features", 0)
    fold_accs: list[float] = []

    for fold in range(cfg["folds"]):
        train_loader, val_loader, test_loader = get_kfold_loaders(
            dataset,
            fold=fold,
            k=cfg["folds"],
            batch_size=cfg["batch_size"],
            seed=cfg["seed"],
            num_workers=0,
            pin_memory=pin,
        )
        model = get_model(
            model_name,
            in_channels=dataset.num_node_features,
            hidden_channels=cfg["hidden_channels"],
            num_layers=cfg["num_layers"],
            num_classes=dataset.num_classes,
            dropout=cfg["dropout"],
            edge_dim=edge_dim,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=20
        )

        desc = f"    fold {fold + 1}/{cfg['folds']}"
        with tqdm(range(cfg["epochs"]), desc=desc, leave=False, ncols=88) as pbar:
            for _ in pbar:
                train_loss, _ = train_epoch(model, train_loader, optimizer, device)
                val_loss, _ = evaluate(model, val_loader, device)
                scheduler.step(val_loss)
                pbar.set_postfix(loss=f"{train_loss:.3f}", val=f"{val_loss:.3f}")

        _, test_acc = evaluate(model, test_loader, device)
        fold_accs.append(test_acc)
        tqdm.write(f"{desc}: acc={test_acc * 100:.1f}%")

    mean = sum(fold_accs) / len(fold_accs)
    std = (sum((a - mean) ** 2 for a in fold_accs) / len(fold_accs)) ** 0.5
    return mean, std


def main() -> None:
    with open(_CONFIG) as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # results[dataset][model] = (mean_acc, std_acc)
    results: dict[str, dict[str, tuple[float, float]]] = {}

    for ds_name in cfg["datasets"]:
        print("=" * 52)
        print(f"Dataset: {ds_name}")
        print("=" * 52)
        dataset = load_cls(ds_name, root=cfg["data_root"])
        print(
            f"  Graphs: {len(dataset)}  |  Features: {dataset.num_node_features}  |  Classes: {dataset.num_classes}\n"
        )

        ds_results: dict[str, tuple[float, float]] = {}

        for method in cfg.get("baselines", []):
            print(f"  [{method}] running...", end="", flush=True)
            try:
                mean, std = run_cls_baseline(
                    method,
                    dataset,
                    folds=cfg["folds"],
                    wl_h=cfg.get("wl_h", 5),
                    seed=cfg["seed"],
                )
            except BaselineNotApplicable as e:
                print(f"\r  [{method:<8}]  skipped ({e})")
                continue
            ds_results[method] = (mean, std)
            print(f"\r  [{method:<8}]  {mean * 100:.1f} ± {std * 100:.1f}%")

        for model_name in cfg["models"]:
            if model_name == "gine" and getattr(dataset, "num_edge_features", 0) == 0:
                print(f"  [{model_name:<8}]  skipped (no edge features)")
                continue
            print(f"  [{model_name}] training {cfg['folds']} folds:")
            mean, std = _run_gnn(model_name, dataset, cfg, device)
            ds_results[model_name] = (mean, std)
            print(f"  [{model_name:<8}]  {mean * 100:.1f} ± {std * 100:.1f}%")

        results[ds_name] = ds_results
        print()

    _print_cls_table(results)
    _save_results(results, cfg)


def _save_results(results: dict, cfg: dict) -> None:
    out_dir = Path("results/graph-cls")
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "config": cfg,
        "results": {
            ds: {
                model: {"mean": round(m, 6), "std": round(s, 6)}
                for model, (m, s) in models.items()
            }
            for ds, models in results.items()
        },
    }
    fname.write_text(json.dumps(payload, indent=2))
    print(f"Results saved to {fname}\n")


def _print_cls_table(results: dict) -> None:
    all_models = list(dict.fromkeys(k for ds in results.values() for k in ds))
    datasets = list(results)
    col_w = 18
    header = f"{'Model':<10}" + "".join(f"{ds:>{col_w}}" for ds in datasets)
    sep = "=" * len(header)
    print(sep)
    print("Summary — accuracy (%, 10-fold CV mean ± std)")
    print(sep)
    print(header)
    print("-" * len(header))
    for model in all_models:
        row = f"{model:<10}"
        for ds in datasets:
            if model in results[ds]:
                m, s = results[ds][model]
                cell = f"{m * 100:.1f} ± {s * 100:.1f}%"
            else:
                cell = "—"
            row += cell.rjust(col_w)
        print(row)
    print()


if __name__ == "__main__":
    main()
