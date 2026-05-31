from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    GINEConv,
    SAGEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

_POOLS = {"sum": global_add_pool, "mean": global_mean_pool, "max": global_max_pool}


def _mlp(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_ch, out_ch),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(),
        nn.Linear(out_ch, out_ch),
    )


class GIN(nn.Module):
    """Graph Isomorphism Network (Xu et al., 2019).

    Uses JK-concatenation of per-layer readouts for maximum expressiveness.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "sum",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(GINConv(_mlp(in_ch, hidden_channels), train_eps=True))
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels * num_layers, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xs = []
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            xs.append(x)
        h = torch.cat([self.pool(xi, batch) for xi in xs], dim=1)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GINE(nn.Module):
    """GIN with edge features (GINEConv, Hu et al., 2020)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        edge_dim: int = 4,
        dropout: float = 0.5,
        pooling: str = "sum",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(
                GINEConv(
                    _mlp(in_ch, hidden_channels), train_eps=True, edge_dim=edge_dim
                )
            )
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels * num_layers, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_attr is None:
            raise ValueError(
                "GINE requires edge_attr. Use a dataset with edge features or switch to GIN."
            )
        xs = []
        for conv in self.convs:
            x = F.relu(conv(x, edge_index, edge_attr=edge_attr))
            xs.append(x)
        h = torch.cat([self.pool(xi, batch) for xi in xs], dim=1)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GCN(nn.Module):
    """Graph Convolutional Network (Kipf & Welling, 2017)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(GCNConv(in_ch, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        h = self.pool(x, batch)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GraphSAGE(nn.Module):
    """GraphSAGE with mean aggregation (Hamilton et al., 2017)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(SAGEConv(in_ch, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        h = self.pool(x, batch)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GAT(nn.Module):
    """Graph Attention Network (Veličković et al., 2018).

    Uses concat=False so output stays hidden_channels per layer.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "mean",
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(
                GATConv(
                    in_ch, hidden_channels, heads=heads, concat=False, dropout=dropout
                )
            )
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = F.elu(bn(conv(x, edge_index)))
        h = self.pool(x, batch)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


_REGISTRY: dict[str, type[nn.Module]] = {
    "gin": GIN,
    "gine": GINE,
    "gcn": GCN,
    "sage": GraphSAGE,
    "gat": GAT,
}

_DEFAULT_POOLING: dict[str, str] = {
    "gin": "sum",
    "gine": "sum",
    "gcn": "mean",
    "sage": "mean",
    "gat": "mean",
}


def get_model(
    name: str,
    in_channels: int,
    hidden_channels: int,
    num_layers: int,
    num_classes: int,
    dropout: float = 0.5,
    pooling: str | None = None,
    heads: int = 4,
    edge_dim: int = 0,
) -> nn.Module:
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Choose from {list(_REGISTRY)}")
    if pooling is None:
        pooling = _DEFAULT_POOLING[name]

    kwargs: dict = dict(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
        pooling=pooling,
    )
    if name == "gat":
        kwargs["heads"] = heads
    if name == "gine":
        kwargs["edge_dim"] = edge_dim

    return _REGISTRY[name](**kwargs)
