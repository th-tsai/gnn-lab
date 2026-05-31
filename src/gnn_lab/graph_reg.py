"""Graph regression — uv run main.py train-graph-reg"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from .baselines import BaselineNotApplicable, run_reg_baseline
from .dataset import load_reg
from .model import get_model
from .train import evaluate_regression, train_epoch_regression

_CONFIG = "config/train-graph-reg.yaml"


def _run_gnn(
    model_name: str,
    train_d,
    val_d,
    test_d,
    in_channels: int,
    edge_dim: int,
    cfg: dict,
    device: torch.device,
) -> float:
    """Train one model, return test MAE."""
    pin = device.type == "cuda"

    def _loader(d, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            d, batch_size=cfg["batch_size"], shuffle=shuffle, num_workers=0, pin_memory=pin
        )

    train_loader = _loader(train_d, shuffle=True)
    val_loader = _loader(val_d)
    test_loader = _loader(test_d)

    model = get_model(
        model_name,
        in_channels=in_channels,
        hidden_channels=cfg["hidden_channels"],
        num_layers=cfg["num_layers"],
        num_classes=1,
        dropout=cfg["dropout"],
        pooling="sum",
        edge_dim=edge_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20
    )

    best_val_mae = float("inf")
    best_state: dict | None = None
    patience = 0
    with tqdm(range(cfg["epochs"]), desc="    training", leave=False, ncols=88) as pbar:
        for _ in pbar:
            train_loss = train_epoch_regression(model, train_loader, optimizer, device)
            val_mae, _ = evaluate_regression(model, val_loader, device)
            scheduler.step(val_mae)
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            pbar.set_postfix(loss=f"{train_loss:.3f}", val_mae=f"{val_mae:.3f}", pat=patience)
            if patience >= 50:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_mae, _ = evaluate_regression(model, test_loader, device)
    return test_mae


def main() -> None:
    with open(_CONFIG) as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # results[dataset][model] = test_mae
    results: dict[str, dict[str, float]] = {}

    for ds_name in cfg["datasets"]:
        print("=" * 52)
        print(f"Dataset: {ds_name}")
        print("=" * 52)

        train_d, val_d, test_d = load_reg(ds_name, root=cfg["data_root"], seed=cfg["seed"])
        in_channels = train_d.num_node_features
        edge_dim = getattr(train_d, "num_edge_features", 0)

        print(f"  Train: {len(train_d)}  |  Val: {len(val_d)}  |  Test: {len(test_d)}")
        print(f"  Node features: {in_channels}  |  Edge features: {edge_dim}\n")

        ds_results: dict[str, float] = {}

        for method in cfg.get("baselines", []):
            print(f"  [{method}] running...", end="", flush=True)
            try:
                mae = run_reg_baseline(method, train_d, test_d)
            except BaselineNotApplicable as e:
                print(f"\r  [{method:<8}]  skipped ({e})")
                continue
            ds_results[method] = mae
            print(f"\r  [{method:<8}]  MAE = {mae:.4f}")

        for model_name in cfg["models"]:
            if model_name == "gine" and edge_dim == 0:
                print(f"  [{model_name:<8}]  skipped (no edge features)")
                continue
            print(f"  [{model_name}] training:")
            mae = _run_gnn(model_name, train_d, val_d, test_d, in_channels, edge_dim, cfg, device)
            ds_results[model_name] = mae
            print(f"  [{model_name:<8}]  MAE = {mae:.4f}")

        results[ds_name] = ds_results
        print()

    _print_reg_table(results)
    _save_results(results, cfg)


def _save_results(results: dict, cfg: dict) -> None:
    out_dir = Path("results/graph-reg")
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "config": cfg,
        "results": {
            ds: {model: round(mae, 6) for model, mae in models.items()}
            for ds, models in results.items()
        },
    }
    fname.write_text(json.dumps(payload, indent=2))
    print(f"Results saved to {fname}\n")


def _print_reg_table(results: dict) -> None:
    all_models = list(dict.fromkeys(k for ds in results.values() for k in ds))
    datasets = list(results)
    col_w = 12
    header = f"{'Model':<10}" + "".join(f"{ds:>{col_w}}" for ds in datasets)
    sep = "=" * len(header)
    print(sep)
    print("Summary — test MAE")
    print(sep)
    print(header)
    print("-" * len(header))
    for model in all_models:
        row = f"{model:<10}"
        for ds in datasets:
            if model in results[ds]:
                cell = f"{results[ds][model]:.4f}"
            else:
                cell = "—"
            row += cell.rjust(col_w)
        print(row)
    print()


if __name__ == "__main__":
    main()
