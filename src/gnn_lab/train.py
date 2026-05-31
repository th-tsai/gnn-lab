from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader


def _prep_edge_attr(batch) -> torch.Tensor | None:
    """Cast edge_attr to float and ensure 2D shape (e.g. ZINC stores it as 1D long)."""
    edge_attr = getattr(batch, "edge_attr", None)
    if edge_attr is None:
        return None
    edge_attr = edge_attr.float()
    if edge_attr.dim() == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    return edge_attr


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = total_correct = total = 0
    for batch in loader:
        batch = batch.to(device)
        edge_attr = getattr(batch, "edge_attr", None)
        optimizer.zero_grad()
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr)
        loss = F.cross_entropy(out, batch.y)
        loss.backward()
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


def train_epoch_regression(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = total = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        edge_attr = _prep_edge_attr(batch)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr).squeeze(-1)
        loss = F.mse_loss(out, batch.y.float().view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        total += batch.num_graphs
    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate_regression(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_mae = total_mse = total = 0
    for batch in loader:
        batch = batch.to(device)
        edge_attr = _prep_edge_attr(batch)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr).squeeze(-1)
        y = batch.y.float().view(-1)
        total_mae += F.l1_loss(out, y, reduction="sum").item()
        total_mse += F.mse_loss(out, y, reduction="sum").item()
        total += batch.num_graphs
    n = max(total, 1)
    return total_mae / n, (total_mse / n) ** 0.5
