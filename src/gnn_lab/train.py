from __future__ import annotations

import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch_geometric.loader import DataLoader


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 0.0,
) -> tuple[float, float]:
    """Train for one epoch.  Pass a GradScaler to enable mixed precision."""
    model.train()
    total_loss = total_correct = total = 0
    for batch in loader:
        batch = batch.to(device)
        edge_attr = getattr(batch, "edge_attr", None)
        optimizer.zero_grad()
        device_type = device.type.split(":")[0]  # "cuda" not "cuda:0"
        with torch.amp.autocast(device_type=device_type, enabled=scaler is not None):
            out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr)
            loss = F.cross_entropy(out, batch.y)
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        total_correct += out.argmax(dim=1).eq(batch.y).sum().item()
        total += batch.num_graphs

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Return (loss, accuracy) on ``loader``."""
    model.eval()
    total_loss = total_correct = total = 0
    for batch in loader:
        batch = batch.to(device)
        edge_attr = getattr(batch, "edge_attr", None)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr)
        loss = F.cross_entropy(out, batch.y)
        total_loss += loss.item() * batch.num_graphs
        total_correct += out.argmax(dim=1).eq(batch.y).sum().item()
        total += batch.num_graphs
    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Return accuracy, weighted F1, and confusion matrix."""
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    for batch in loader:
        batch = batch.to(device)
        edge_attr = getattr(batch, "edge_attr", None)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr)
        all_preds.extend(out.argmax(dim=1).cpu().tolist())
        all_labels.extend(batch.y.cpu().tolist())
    acc = sum(p == gt for p, gt in zip(all_preds, all_labels)) / len(all_labels)
    f1 = float(f1_score(all_labels, all_preds, average="weighted"))
    cm = confusion_matrix(all_labels, all_preds)
    return {"acc": acc, "f1": f1, "confusion_matrix": cm}
