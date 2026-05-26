from __future__ import annotations

import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch_geometric.loader import DataLoader

# ---------------------------------------------------------------------------
# Graph classification
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Node classification (transductive — uses masks within a single graph)
# ---------------------------------------------------------------------------


def train_epoch_node(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
) -> float:
    """One epoch of node-classification training on train_mask nodes."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x.float(), data.edge_index, data.batch)
        mask = data.train_mask
        loss = F.cross_entropy(out[mask], data.y[mask].long())
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_node(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mask_attr: str = "val_mask",
) -> tuple[float, float]:
    """Return (loss, accuracy) on nodes selected by ``mask_attr``."""
    model.eval()
    total_loss = total_correct = total = 0
    for data in loader:
        data = data.to(device)
        out = model(data.x.float(), data.edge_index, data.batch)
        mask = getattr(data, mask_attr)
        loss = F.cross_entropy(out[mask], data.y[mask].long())
        total_loss += loss.item()
        total_correct += out[mask].argmax(dim=1).eq(data.y[mask].long()).sum().item()
        total += int(mask.sum())
    n = max(len(loader), 1)
    return total_loss / n, total_correct / max(total, 1)


# ---------------------------------------------------------------------------
# Graph regression
# ---------------------------------------------------------------------------


def train_epoch_regression(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
    target_idx: int | None = None,
) -> float:
    """One epoch of graph-regression training (MSE loss).

    ``target_idx``: for multi-target datasets (QM9), selects which column of
    ``batch.y`` to use. Pass ``None`` for single-target datasets (ZINC).
    """
    model.train()
    total_loss = total = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        edge_attr = getattr(batch, "edge_attr", None)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr).squeeze(-1)
        y = batch.y.float()
        if target_idx is not None:
            y = y[:, target_idx]
        loss = F.mse_loss(out, y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        total += batch.num_graphs
    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate_regression(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_idx: int | None = None,
) -> tuple[float, float]:
    """Return (MAE, RMSE) on ``loader``."""
    model.eval()
    total_mae = total_mse = total = 0
    for batch in loader:
        batch = batch.to(device)
        edge_attr = getattr(batch, "edge_attr", None)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr).squeeze(-1)
        y = batch.y.float()
        if target_idx is not None:
            y = y[:, target_idx]
        total_mae += F.l1_loss(out, y, reduction="sum").item()
        total_mse += F.mse_loss(out, y, reduction="sum").item()
        total += batch.num_graphs
    n = max(total, 1)
    return total_mae / n, (total_mse / n) ** 0.5  # (MAE, RMSE)


# ---------------------------------------------------------------------------
# Edge regression (dot-product prediction on node embeddings)
# ---------------------------------------------------------------------------


def _edge_predictions(node_emb: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Dot product of source and destination node embeddings."""
    src, dst = edge_index
    return (node_emb[src] * node_emb[dst]).sum(dim=-1)


def train_epoch_edge_reg(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
) -> float:
    """One epoch of edge-regression training.

    The model must return node embeddings (``output_level="edge"``). Edge
    predictions are computed as the dot product of source and destination
    node embeddings.  Targets are taken from ``batch.edge_attr`` (first column
    if multi-dimensional).
    """
    model.train()
    total_loss = total = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        node_emb = model(batch.x.float(), batch.edge_index, batch.batch)
        preds = _edge_predictions(node_emb, batch.edge_index)
        edge_y = batch.edge_attr.float()
        if edge_y.dim() > 1:
            edge_y = edge_y[:, 0]
        loss = F.mse_loss(preds, edge_y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * batch.num_edges
        total += batch.num_edges
    return total_loss / max(total, 1)


# ---------------------------------------------------------------------------
# Link prediction (binary edge existence)
# ---------------------------------------------------------------------------


def train_epoch_link(
    model: torch.nn.Module,
    data,
    edge_index: torch.Tensor,
    edge_label_index: torch.Tensor,
    edge_labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
) -> float:
    """One epoch of link prediction training via dot-product edge scoring.

    ``model`` should use ``output_level="edge"`` to return raw node embeddings.
    ``edge_label_index``: ``[2, num_edges]`` with both positive and negative edges.
    ``edge_labels``: ``[num_edges]`` binary (1 = positive, 0 = negative).
    """
    model.train()
    data = data.to(device)
    optimizer.zero_grad()
    node_emb = model(data.x.float(), edge_index.to(device), batch=None)
    src, dst = edge_label_index.to(device)
    scores = (node_emb[src] * node_emb[dst]).sum(dim=-1)
    loss = F.binary_cross_entropy_with_logits(scores, edge_labels.float().to(device))
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate_link(
    model: torch.nn.Module,
    data,
    edge_index: torch.Tensor,
    pos_edges: torch.Tensor,
    neg_edges: torch.Tensor,
    device: torch.device,
    k: int = 50,
) -> dict:
    """Compute Hits@K and MRR on positive vs negative edges.

    ``pos_edges``: ``[2, num_pos]``
    ``neg_edges``: ``[2, num_neg]`` — OGB-style negatives for fair comparison.

    Rank of each positive = number of negatives with score ≥ positive score + 1.
    Hits@K = fraction of positives with rank ≤ K.
    """
    model.eval()
    data = data.to(device)
    node_emb = model(data.x.float(), edge_index.to(device), batch=None)

    pos_scores = (node_emb[pos_edges[0].to(device)] * node_emb[pos_edges[1].to(device)]).sum(dim=-1)
    neg_scores = (node_emb[neg_edges[0].to(device)] * node_emb[neg_edges[1].to(device)]).sum(dim=-1)

    # Batch over positives to cap memory at ~10M comparisons per chunk
    n_pos = pos_scores.numel()
    max_batch = max(1, 10_000_000 // max(neg_scores.numel(), 1))
    ranks = torch.zeros(n_pos, dtype=torch.long, device=device)
    for i in range(0, n_pos, max_batch):
        ps = pos_scores[i : i + max_batch]
        ranks[i : i + max_batch] = (neg_scores.unsqueeze(0) >= ps.unsqueeze(1)).sum(dim=1) + 1

    hits_at_k = float((ranks <= k).float().mean().item())
    mrr = float((1.0 / ranks.float()).mean().item())
    return {"hits_at_k": hits_at_k, "mrr": mrr, "k": k}


@torch.no_grad()
def evaluate_edge_reg(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Return (MAE, RMSE) on edge regression ``loader``."""
    model.eval()
    total_mae = total_mse = total = 0
    for batch in loader:
        batch = batch.to(device)
        node_emb = model(batch.x.float(), batch.edge_index, batch.batch)
        preds = _edge_predictions(node_emb, batch.edge_index)
        edge_y = batch.edge_attr.float()
        if edge_y.dim() > 1:
            edge_y = edge_y[:, 0]
        total_mae += F.l1_loss(preds, edge_y, reduction="sum").item()
        total_mse += F.mse_loss(preds, edge_y, reduction="sum").item()
        total += batch.num_edges
    n = max(total, 1)
    return total_mae / n, (total_mse / n) ** 0.5  # (MAE, RMSE)
