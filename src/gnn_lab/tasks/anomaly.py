"""Graph anomaly detection — ``uv run main.py anomaly``.

Detect anomalous nodes using graph structure as context.  Implements two
complementary approaches:

Approach A — GNN + Reconstruction (unsupervised)
    Encode nodes with GNN, decode to reconstruct node features and adjacency.
    Anomaly score = alpha * feature_reconstruction_error + (1-alpha) * structure_error.
    Does NOT use labels during training — evaluated by AUROC on labels.

Approach B — GNN embeddings + IsolationForest (semi-supervised)
    Train GNN for node classification on labelled normal nodes, then score
    all nodes using IsolationForest on their embeddings.
    Uses a fraction of normal-class labels for GNN training.

Supported datasets
------------------
elliptic:  Bitcoin transaction graph. EllipticBitcoinDataset.
           Requires torch_geometric >= 2.3.
yelpchi:   Yelp review fraud graph. Requires: uv add pygod.
amazon:    Amazon product review fraud. Requires: uv add pygod.

Evaluation
----------
Primary metric: AUROC (imbalanced labels make accuracy misleading).
Also reports: AP (Average Precision), since anomaly ratios are low.

Usage
-----
    uv run main.py anomaly --dataset elliptic --approach gae --epochs 100
    uv run main.py anomaly --dataset yelpchi --approach isoforest
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from ..dataset import load_elliptic, load_pygod_dataset
from ..model import get_model


# ---------------------------------------------------------------------------
# Graph Autoencoder for anomaly detection
# ---------------------------------------------------------------------------

class _FeatureDecoder(nn.Module):
    """MLP to reconstruct node features from embeddings."""

    def __init__(self, emb_dim: int, feat_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, feat_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


@torch.no_grad()
def _anomaly_scores_gae(
    encoder: nn.Module,
    feat_decoder: _FeatureDecoder,
    data,
    device: torch.device,
    alpha: float,
) -> np.ndarray:
    """Compute per-node anomaly scores = reconstruction error."""
    encoder.eval(); feat_decoder.eval()
    data = data.to(device)
    z = encoder(data.x.float(), data.edge_index, batch=None)

    feat_err = F.mse_loss(feat_decoder(z), data.x.float(), reduction="none").mean(dim=1)

    # Structure reconstruction: sigmoid(z @ z.T) vs adjacency
    # Approximate with sampled edges to avoid O(N²) memory on large graphs
    n = data.num_nodes
    sample_size = min(n, 1000)
    idx = torch.randperm(n, device=device)[:sample_size]
    z_sub = z[idx]
    adj_pred = torch.sigmoid(z_sub @ z.T)  # [sample, n]

    # Build binary adjacency for sampled nodes
    from torch_geometric.utils import to_dense_adj
    adj_full = to_dense_adj(data.edge_index, max_num_nodes=n).squeeze(0)  # [n, n]
    adj_sub = adj_full[idx]  # [sample, n]
    struct_err_sub = F.binary_cross_entropy(
        adj_pred.clamp(1e-6, 1 - 1e-6), adj_sub.to(device), reduction="none"
    ).mean(dim=1)

    # Expand struct_err to all nodes by assigning mean for non-sampled nodes
    struct_err = torch.full((n,), struct_err_sub.mean().item(), device=device)
    struct_err[idx] = struct_err_sub

    scores = alpha * feat_err + (1.0 - alpha) * struct_err
    return scores.cpu().numpy()


def _train_gae(
    encoder: nn.Module,
    feat_decoder: _FeatureDecoder,
    data,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    alpha: float,
    grad_clip: float,
) -> float:
    encoder.train(); feat_decoder.train()
    data = data.to(device)
    optimizer.zero_grad()
    z = encoder(data.x.float(), data.edge_index, batch=None)

    feat_loss = F.mse_loss(feat_decoder(z), data.x.float())

    # Structure loss: reconstruct adjacency via dot product (sampled for memory)
    n = data.num_nodes
    sample_size = min(n, 512)
    idx = torch.randperm(n, device=device)[:sample_size]
    z_sub = z[idx]
    adj_pred = torch.sigmoid(z_sub @ z.T)
    from torch_geometric.utils import to_dense_adj
    adj_full = to_dense_adj(data.edge_index, max_num_nodes=n).squeeze(0).to(device)
    adj_sub = adj_full[idx]
    struct_loss = F.binary_cross_entropy(
        adj_pred.clamp(1e-6, 1 - 1e-6), adj_sub
    )

    loss = alpha * feat_loss + (1.0 - alpha) * struct_loss
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(feat_decoder.parameters()),
            grad_clip,
        )
    optimizer.step()
    return loss.item()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Graph anomaly detection")
    p.add_argument("--dataset", default="elliptic",
                   choices=["elliptic", "yelpchi", "amazon"])
    p.add_argument("--approach", default="gae",
                   choices=["gae", "isoforest"],
                   help="gae = GNN autoencoder (unsupervised); "
                        "isoforest = GNN embeddings + IsolationForest")
    p.add_argument("--model", default="sage", choices=["gin", "gcn", "sage", "gat"])
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Weight of feature reconstruction vs structure reconstruction (GAE)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    return p.parse_args()


def _load_dataset(args: argparse.Namespace):
    if args.dataset == "elliptic":
        dataset = load_elliptic(root=f"{args.data_root}/elliptic")
        data = dataset[0]
    elif args.dataset in ("yelpchi", "amazon"):
        data = load_pygod_dataset(args.dataset)
    else:
        raise SystemExit(f"Unknown dataset: {args.dataset!r}")
    return data


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Loading {args.dataset}...")
    data = _load_dataset(args)

    if hasattr(data, "y") and data.y is not None:
        y_np = data.y.numpy().ravel()
        if args.dataset == "elliptic":
            # Elliptic: label 2 = unlabeled/unknown — exclude from evaluation
            known_mask = y_np != 2
        else:
            # Amazon/YelpChi: multi-class (0=inlier, 1=contextual, 2=structural, 3=both)
            # binarize so AUROC/AP receive {0, 1} labels
            y_np = (y_np != 0).astype(int)
            known_mask = np.ones(len(y_np), dtype=bool)
        anomaly_ratio = float(y_np[known_mask].mean()) if known_mask.any() else float(y_np.mean())
    else:
        y_np = np.zeros(data.num_nodes)
        known_mask = np.ones(data.num_nodes, dtype=bool)
        anomaly_ratio = 0.0

    print(f"  Nodes: {data.num_nodes} | Edges: {data.num_edges}")
    print(f"  Anomaly ratio: {anomaly_ratio:.2%} (known nodes: {known_mask.sum()})")

    if data.x is None:
        from torch_geometric.utils import degree as pyg_degree
        deg = pyg_degree(data.edge_index[0], num_nodes=data.num_nodes).long()
        max_deg = int(deg.max().item())
        one_hot = torch.zeros(data.num_nodes, max_deg + 1)
        one_hot.scatter_(1, deg.unsqueeze(1), 1.0)
        data.x = one_hot
        print(f"  No node features — using one-hot degree ({max_deg + 1}-dim)")

    in_channels = data.x.size(1)

    if args.approach == "gae":
        _run_gae(args, data, device, y_np, known_mask, in_channels)
    else:
        _run_isoforest(args, data, device, y_np, known_mask, in_channels)


def _run_gae(
    args: argparse.Namespace,
    data,
    device: torch.device,
    y_np: np.ndarray,
    known_mask: np.ndarray,
    in_channels: int,
) -> None:
    """Train GAE encoder + feature decoder; score by reconstruction error."""
    encoder = get_model(
        args.model,
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=1,  # unused with output_level="edge"
        dropout=args.dropout,
        output_level="edge",
    ).to(device)

    # Embedding dimension depends on model/jk mode
    # For GIN with num_layers=L: hidden_channels * L; for others with jk="last": hidden_channels
    # Use a small forward pass to detect it
    with torch.no_grad():
        _x = data.x[:2].float().to(device)
        _ei = torch.zeros(2, 1, dtype=torch.long, device=device)
        _emb = encoder(_x, _ei, batch=None)
    emb_dim = _emb.size(1)

    feat_decoder = _FeatureDecoder(emb_dim, in_channels).to(device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(feat_decoder.parameters()),
        lr=args.lr,
    )

    print(f"  Approach: GAE | Encoder: {args.model.upper()} | Emb dim: {emb_dim}")
    print(f"  Alpha (feat vs struct): {args.alpha}")

    for epoch in range(1, args.epochs + 1):
        loss = _train_gae(encoder, feat_decoder, data, optimizer, device, args.alpha, args.grad_clip)
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {loss:.4f}")

    scores = _anomaly_scores_gae(encoder, feat_decoder, data, device, args.alpha)
    _report_metrics(scores, y_np, known_mask)


def _run_isoforest(
    args: argparse.Namespace,
    data,
    device: torch.device,
    y_np: np.ndarray,
    known_mask: np.ndarray,
    in_channels: int,
) -> None:
    """Extract node embeddings with GNN, score with IsolationForest."""
    from sklearn.ensemble import IsolationForest

    encoder = get_model(
        args.model,
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=1,
        dropout=args.dropout,
        output_level="edge",
    ).to(device)

    optimizer = torch.optim.Adam(encoder.parameters(), lr=args.lr)

    print(f"  Approach: GNN + IsolationForest | Encoder: {args.model.upper()}")

    # Train encoder unsupervised: reconstruction of node features (feature autoencoder)
    # This avoids using labels and provides a semi-supervised embedding signal
    with torch.no_grad():
        _x = data.x[:2].float().to(device)
        _ei = torch.zeros(2, 1, dtype=torch.long, device=device)
        _emb = encoder(_x, _ei, batch=None)
    emb_dim = _emb.size(1)
    feat_decoder = _FeatureDecoder(emb_dim, in_channels).to(device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(feat_decoder.parameters()),
        lr=args.lr,
    )

    for epoch in range(1, args.epochs + 1):
        encoder.train(); feat_decoder.train()
        data_dev = data.to(device)
        optimizer.zero_grad()
        z = encoder(data_dev.x.float(), data_dev.edge_index, batch=None)
        loss = F.mse_loss(feat_decoder(z), data_dev.x.float())
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Feature recon loss: {loss.item():.4f}")

    encoder.eval()
    with torch.no_grad():
        data_dev = data.to(device)
        emb = encoder(data_dev.x.float(), data_dev.edge_index, batch=None).cpu().numpy()

    iso = IsolationForest(n_estimators=200, random_state=args.seed, n_jobs=-1)
    iso.fit(emb)
    # IsolationForest returns negative scores for anomalies; flip for AUROC convention
    scores = -iso.score_samples(emb)
    _report_metrics(scores, y_np, known_mask)


def _report_metrics(
    scores: np.ndarray,
    y_np: np.ndarray,
    known_mask: np.ndarray,
) -> None:
    """Report AUROC and AP on nodes with known labels."""
    y_known = y_np[known_mask]
    s_known = scores[known_mask]
    auroc = roc_auc_score(y_known, s_known)
    ap = average_precision_score(y_known, s_known)
    print(f"\nAUROC: {auroc:.4f} | AP: {ap:.4f}")
    print(f"(Random baseline: AUROC≈0.50, AP≈{y_known.mean():.3f})")


if __name__ == "__main__":
    main()
