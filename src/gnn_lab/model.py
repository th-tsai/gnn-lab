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


def _mlp(in_ch: int, out_ch: int, use_bn: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_ch, out_ch)]
    if use_bn:
        layers.append(nn.BatchNorm1d(out_ch))
    layers += [nn.ReLU(), nn.Linear(out_ch, out_ch)]
    return nn.Sequential(*layers)


def _jk_aggregate(
    xs: list[torch.Tensor],
    mode: str,
    pool_fn,
    batch: torch.Tensor,
) -> torch.Tensor:
    """Combine per-layer node embeddings into one graph-level vector."""
    if mode == "cat":
        return torch.cat([pool_fn(x, batch) for x in xs], dim=1)
    if mode == "max":
        stacked = torch.stack(xs, dim=0).max(dim=0).values
        return pool_fn(stacked, batch)
    return pool_fn(xs[-1], batch)  # "last"


def _jk_node(xs: list[torch.Tensor], mode: str) -> torch.Tensor:
    """Combine per-layer node embeddings at node level (no pooling)."""
    if mode == "cat":
        return torch.cat(xs, dim=1)
    if mode == "max":
        return torch.stack(xs, dim=0).max(dim=0).values
    return xs[-1]  # "last"


class GIN(nn.Module):
    """Graph Isomorphism Network.

    Always uses JK-concatenation of per-layer readouts (the formulation from
    Xu et al., 2019 that achieves maximum expressiveness).
    Pooling defaults to sum; change with ``pooling`` arg.

    ``output_level`` controls what is returned:
    - ``"graph"``: pool → lin1 → lin2 (default, graph classification/regression)
    - ``"node"``: JK-cat at node level → lin1 → lin2 (node classification)
    - ``"edge"``: raw JK-cat node embeddings (edge regression — no head)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "sum",
        output_level: str = "graph",
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(GINConv(_mlp(in_ch, hidden_channels, use_bn=use_bn), train_eps=True))
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels * num_layers, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.output_level = output_level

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

        if self.output_level == "edge":
            return torch.cat(xs, dim=1)

        if self.output_level == "node":
            h = torch.cat(xs, dim=1)
        else:  # "graph"
            h = torch.cat([self.pool(xi, batch) for xi in xs], dim=1)

        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GINE(nn.Module):
    """GIN with edge features (GINEConv, Hu et al., 2020).

    Requires datasets that carry ``edge_attr``.  MUTAG has 4-dim bond-type
    features; pass ``edge_dim=4`` (or the dataset's ``num_edge_features``).
    Architecture is otherwise identical to GIN.
    Same ``output_level`` semantics as GIN.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        edge_dim: int = 4,
        dropout: float = 0.5,
        pooling: str = "sum",
        output_level: str = "graph",
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(GINEConv(_mlp(in_ch, hidden_channels, use_bn=use_bn), train_eps=True, edge_dim=edge_dim))
        self.pool = _POOLS[pooling]
        self.lin1 = nn.Linear(hidden_channels * num_layers, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.output_level = output_level

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_attr is None:
            raise ValueError(
                "GINE requires edge_attr but received None. "
                "Use a dataset with edge features (e.g. MUTAG) or switch to GIN."
            )
        xs = []
        for conv in self.convs:
            x = F.relu(conv(x, edge_index, edge_attr=edge_attr))
            xs.append(x)

        if self.output_level == "edge":
            return torch.cat(xs, dim=1)

        if self.output_level == "node":
            h = torch.cat(xs, dim=1)
        else:  # "graph"
            h = torch.cat([self.pool(xi, batch) for xi in xs], dim=1)

        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GCN(nn.Module):
    """Graph Convolutional Network with optional Jumping Knowledge.

    ``jk`` controls how per-layer node representations are combined:
    - ``"last"`` (default): only the final layer is pooled (original GCN).
    - ``"cat"``: each layer is pooled then concatenated (wider head).
    - ``"max"``: element-wise max across layers before pooling.

    Same ``output_level`` semantics as GIN.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "mean",
        jk: str = "last",
        output_level: str = "graph",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(GCNConv(in_ch, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.pool = _POOLS[pooling]
        self.jk = jk
        head_in = hidden_channels * num_layers if jk == "cat" else hidden_channels
        self.lin1 = nn.Linear(head_in, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.output_level = output_level

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xs = []
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
            xs.append(x)

        if self.output_level == "edge":
            return _jk_node(xs, self.jk)

        if self.output_level == "node":
            h = _jk_node(xs, self.jk)
        else:  # "graph"
            h = _jk_aggregate(xs, self.jk, self.pool, batch)

        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GraphSAGE(nn.Module):
    """GraphSAGE with mean aggregation and optional Jumping Knowledge.

    Same ``jk`` options as GCN: ``"last"``, ``"cat"``, ``"max"``.
    Same ``output_level`` semantics as GIN.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.5,
        pooling: str = "mean",
        jk: str = "last",
        output_level: str = "graph",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(SAGEConv(in_ch, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.pool = _POOLS[pooling]
        self.jk = jk
        head_in = hidden_channels * num_layers if jk == "cat" else hidden_channels
        self.lin1 = nn.Linear(head_in, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.output_level = output_level

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xs = []
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
            xs.append(x)

        if self.output_level == "edge":
            return _jk_node(xs, self.jk)

        if self.output_level == "node":
            h = _jk_node(xs, self.jk)
        else:  # "graph"
            h = _jk_aggregate(xs, self.jk, self.pool, batch)

        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)


class GAT(nn.Module):
    """Graph Attention Network (Veličković et al., 2018).

    Each layer uses ``heads`` attention heads with ``concat=False`` (heads are
    averaged), so the output dimension stays ``hidden_channels`` throughout.
    This makes the architecture directly comparable to GCN and GraphSAGE.
    Supports the same ``jk``, ``pooling``, and ``output_level`` options.

    The attention coefficients from the last layer can be inspected via
    ``explain.py`` to see which edges the model relies on most.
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
        jk: str = "last",
        output_level: str = "graph",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            # concat=False: average over heads → output stays hidden_channels
            self.convs.append(
                GATConv(in_ch, hidden_channels, heads=heads, concat=False, dropout=dropout)
            )
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.pool = _POOLS[pooling]
        self.jk = jk
        head_in = hidden_channels * num_layers if jk == "cat" else hidden_channels
        self.lin1 = nn.Linear(head_in, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.output_level = output_level

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xs = []
        for conv, bn in zip(self.convs, self.bns):
            x = F.elu(bn(conv(x, edge_index)))
            xs.append(x)

        if self.output_level == "edge":
            return _jk_node(xs, self.jk)

        if self.output_level == "node":
            h = _jk_node(xs, self.jk)
        else:  # "graph"
            h = _jk_aggregate(xs, self.jk, self.pool, batch)

        h = F.relu(self.lin1(h))
        # GAT: rely on attention dropout in GATConv (set via dropout=self.dropout
        # in __init__). A second dropout layer here was empirically too aggressive
        # at dropout=0.5 and contributed to high variance.
        return self.lin2(h)


class GAT_paper(nn.Module):
    """GAT faithful to Veličković et al. 2018: hidden layers concat heads,
    final layer averages them. Higher capacity than the simplified GAT
    (which uses concat=False throughout).
    Supports ``output_level`` for node and edge tasks (uses final layer output).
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
        jk: str = "last",
        output_level: str = "graph",
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels * heads
            is_last = i == num_layers - 1
            self.convs.append(
                GATConv(in_ch, hidden_channels, heads=heads, concat=not is_last, dropout=dropout)
            )
            bn_dim = hidden_channels if is_last else hidden_channels * heads
            self.bns.append(nn.BatchNorm1d(bn_dim))
        self.pool = _POOLS[pooling]
        self.jk = jk
        if jk == "cat":
            raise NotImplementedError("jk='cat' for GAT_paper not supported; use 'last' or 'max'")
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.output_level = output_level

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = F.elu(bn(conv(x, edge_index)))

        if self.output_level == "edge":
            return x
        if self.output_level == "node":
            h = x
        else:  # "graph"
            h = self.pool(x, batch)

        h = F.relu(self.lin1(h))
        return self.lin2(h)


_REGISTRY: dict[str, type[nn.Module]] = {
    "gin": GIN,
    "gine": GINE,
    "gcn": GCN,
    "sage": GraphSAGE,
    "gat": GAT,
    "gat_paper": GAT_paper,
}

_DEFAULT_POOLING: dict[str, str] = {
    "gin": "sum",
    "gine": "sum",
    "gcn": "mean",
    "sage": "mean",
    "gat": "mean",
    "gat_paper": "mean",
}


def get_model(
    name: str,
    in_channels: int,
    hidden_channels: int,
    num_layers: int,
    num_classes: int,
    dropout: float = 0.5,
    pooling: str | None = None,
    jk: str = "last",
    heads: int = 4,
    edge_dim: int = 0,
    output_level: str = "graph",
    use_bn: bool = True,
) -> nn.Module:
    """Instantiate a model by name.

    Args:
        name: One of ``gin``, ``gine``, ``gcn``, ``sage``, ``gat``, ``gat_paper``.
        pooling: Graph readout — ``"sum"``, ``"mean"``, or ``"max"``.
                 Defaults to ``"sum"`` for GIN/GINE, ``"mean"`` otherwise.
        jk: Jumping Knowledge mode for GCN/SAGE/GAT — ``"last"``, ``"cat"``, or ``"max"``.
        heads: Number of attention heads (GAT only).
        edge_dim: Edge-feature dimensionality (GINE only).
        output_level: ``"graph"`` (default), ``"node"``, or ``"edge"``.
    """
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
        output_level=output_level,
    )
    if name in ("gcn", "sage", "gat", "gat_paper"):
        kwargs["jk"] = jk
    if name in ("gat", "gat_paper"):
        kwargs["heads"] = heads
    if name == "gine":
        kwargs["edge_dim"] = edge_dim
    if name in ("gin", "gine"):
        kwargs["use_bn"] = use_bn

    return _REGISTRY[name](**kwargs)
