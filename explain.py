"""GNNExplainer attribution for trained GNN models.

Loads a checkpoint saved by ``main.py --save-dir`` and uses
``torch_geometric.explain.GNNExplainer`` to identify the most important
nodes and edges for a given graph's prediction.  Results are saved as a
PNG using networkx for layout.

Usage::

    # First train and save a checkpoint
    uv run python main.py --model gin --dataset MUTAG --save-dir checkpoints/

    # Then explain a graph (default: graph 0)
    uv run python explain.py --checkpoint checkpoints/MUTAG_gin_best.pt \\
                              --dataset MUTAG --model gin

    # Explain graph index 5, save to a custom output dir
    uv run python explain.py --checkpoint checkpoints/MUTAG_gin_best.pt \\
                              --dataset MUTAG --model gin --graph-idx 5 --out-dir explanations/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import to_networkx

from dataset import load_dataset
from model import get_model


def explain_graph(
    model: torch.nn.Module,
    data,
    device: torch.device,
    epochs: int = 200,
) -> tuple:
    """Run GNNExplainer and return (node_mask, edge_mask) tensors."""
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="graph",
            return_type="raw",
        ),
    )
    data = data.to(device)
    explanation = explainer(
        x=data.x.float(),
        edge_index=data.edge_index,
        batch=torch.zeros(data.num_nodes, dtype=torch.long, device=device),
        edge_attr=getattr(data, "edge_attr", None),
    )
    return explanation.node_mask, explanation.edge_mask


def visualize_explanation(
    data,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    title: str,
    save_path: Path,
) -> None:
    G = to_networkx(data, to_undirected=True)
    pos = nx.spring_layout(G, seed=42)

    # Node importance = mean over feature dimension
    node_importance = (
        node_mask.mean(dim=-1).cpu().numpy() if node_mask.dim() > 1 else node_mask.cpu().numpy()
    )
    node_importance = (node_importance - node_importance.min()) / (
        node_importance.max() - node_importance.min() + 1e-8
    )

    edge_importance = edge_mask.cpu().numpy()
    # Build (u,v) → importance map; PyG edges are interleaved (not sorted by direction),
    # so we cannot assume [:n//2] are the forward edges.  Take the max over both directions.
    src, dst = data.edge_index
    imp_by_pair: dict[tuple[int, int], float] = {}
    for i, (u, v) in enumerate(zip(src.tolist(), dst.tolist())):
        key = (min(u, v), max(u, v))
        imp_by_pair[key] = max(imp_by_pair.get(key, 0.0), float(edge_importance[i]))

    edges = list(G.edges())
    raw = [imp_by_pair.get((min(u, v), max(u, v)), 0.0) for u, v in edges]
    lo, hi = min(raw), max(raw)
    edge_imp_undirected = [(v - lo) / (hi - lo + 1e-8) for v in raw]

    fig, ax = plt.subplots(figsize=(7, 6))
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_importance,
        cmap="Reds",
        node_size=300,
        vmin=0,
        vmax=1,
    )
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edgelist=edges,
        edge_color=edge_imp_undirected,
        edge_cmap=plt.cm.Blues,
        width=2.5,
        alpha=0.8,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    ax.set_title(title)
    ax.axis("off")

    sm_node = plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1))
    sm_edge = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(0, 1))
    fig.colorbar(sm_node, ax=ax, fraction=0.03, pad=0.01, label="Node importance")
    fig.colorbar(sm_edge, ax=ax, fraction=0.03, pad=0.06, label="Edge importance")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved explanation to {save_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="GNNExplainer attribution")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--dataset", default="MUTAG")
    p.add_argument("--model", default="gin", choices=["gin", "gine", "gcn", "sage", "gat"])
    p.add_argument("--graph-idx", type=int, default=0, help="Index of graph to explain")
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--jk", default="last", choices=["last", "cat", "max"])
    p.add_argument("--explainer-epochs", type=int, default=200)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default="explanations", help="Directory for output PNGs")
    args = p.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    dataset = load_dataset(args.dataset)
    edge_dim = dataset.num_edge_features if hasattr(dataset, "num_edge_features") else 0

    model = get_model(
        args.model,
        in_channels=dataset.num_node_features,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=dataset.num_classes,
        dropout=args.dropout,
        jk=args.jk,
        heads=args.heads,
        edge_dim=edge_dim,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    data = dataset[args.graph_idx]
    true_label = int(data.y)
    with torch.no_grad():
        batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        edge_attr = getattr(data.to(device), "edge_attr", None)
        logits = model(data.x.float().to(device), data.edge_index.to(device), batch, edge_attr)
        pred_label = int(logits.argmax(dim=-1))

    print(f"Graph {args.graph_idx}: true={true_label}  predicted={pred_label}")

    node_mask, edge_mask = explain_graph(model, data, device, epochs=args.explainer_epochs)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    title = (
        f"{args.dataset} graph {args.graph_idx} | {args.model.upper()} | "
        f"true={true_label} pred={pred_label}"
    )
    out_path = Path(args.out_dir) / f"{args.dataset}_{args.model}_graph{args.graph_idx}.png"
    visualize_explanation(data, node_mask, edge_mask, title, out_path)


if __name__ == "__main__":
    main()
