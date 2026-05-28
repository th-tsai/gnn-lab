# gnn-lab

A clean reference implementation of GNNs across two task families:

- **Graph classification** — MUTAG, PROTEINS (TU benchmarks)
- **Graph regression** — ZINC, QM9

Five architectures: GIN, GINE, GCN, GraphSAGE, GAT.

---

## Installation

Requires Python ≥ 3.13 and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/your-handle/gnn-lab
cd gnn-lab
uv sync
```

---

## Quick Start

```
uv run main.py <command> [args...]
```

### Graph classification

```bash
uv run main.py train --dataset MUTAG --model gin --epochs 100
uv run main.py train --dataset PROTEINS --model sage --epochs 100
```

### Graph regression

```bash
uv run main.py train-reg --dataset zinc --model gin --epochs 300
uv run main.py train-reg --dataset qm9 --target 7 --model gin
```

---

## Datasets

### Graph classification

| Dataset | Graphs | Avg nodes | Classes | Node features |
|---------|--------|-----------|---------|---------------|
| MUTAG | 188 | 17.9 | 2 | 7 (atom type) |
| PROTEINS | 1,113 | 39.1 | 2 | 3 (continuous) |

### Graph regression

| Dataset | Graphs | Target | Metric |
|---------|--------|--------|--------|
| ZINC (subset) | 12,000 | Penalized logP | MAE |
| QM9 | 130,831 | 19 quantum chemistry properties | MAE |

---

## Models

| Model | Conv | Pool | Edge features | Notes |
|-------|------|------|---------------|-------|
| **GIN** | GINConv + BN | sum | no | Max expressiveness (Xu et al. 2019) |
| **GINE** | GINEConv | sum | yes | GIN + edge features; use for ZINC |
| **GCN** | GCNConv + BN | mean | no | Kipf & Welling 2017 |
| **GraphSAGE** | SAGEConv + BN | mean | no | Most robust across datasets |
| **GAT** | GATConv + BN | mean | no | Veličković et al. 2018 |

---

## Classical Baselines

Run these before training any GNN to establish what a non-deep model can achieve.

```bash
# Graph classification
uv run main.py baseline --task graph-cls --method wl-svm --dataset MUTAG
uv run main.py baseline --task graph-cls --method rf --dataset PROTEINS

# Graph regression
uv run main.py baseline --task graph-reg --method wl-svr
uv run main.py baseline --task graph-reg --method rf
```

| Task | `wl-svm` / `wl-svr` | `rf` |
|------|----------------------|------|
| Graph cls | WL subtree kernel + linear SVM | RF on graph stats + node feature moments |
| Graph reg | WL subtree kernel + SVR (ZINC) | RF on graph stats + node feature moments (ZINC) |

---

## Results

### Graph classification (test accuracy %)

| Dataset | WL-SVM | RF | GIN | GCN | GraphSAGE | GAT |
|---------|--------|----|-----|-----|-----------|-----|
| MUTAG | — | — | — | — | — | — |
| PROTEINS | — | — | — | — | — | — |

### Graph regression (test MAE)

| Dataset | WL-SVR | RF | GIN | GINE | GraphSAGE |
|---------|--------|----|-----|------|-----------|
| ZINC | — | — | — | — | — |
| QM9 (U0) | — | — | — | — | — |

---

## CLI Reference

### `train` — graph classification

```
--dataset         TUDataset name (default: MUTAG)
--model           gin | gine | gcn | sage | gat (default: gin)
--hidden-channels Hidden dimension (default: 64)
--num-layers      Number of conv layers (default: 5)
--dropout         Dropout rate (default: 0.5)
--lr              Learning rate (default: 0.01)
--epochs          Training epochs (default: 100)
--batch-size      Mini-batch size (default: 32)
--pooling         sum | mean | max
--jk              last | cat | max (default: last)
--patience        Early stopping patience, 0=off (default: 0)
--amp             Enable mixed-precision (CUDA only)
--compile         torch.compile the model
--grad-clip       Max gradient norm (default: 1.0)
--save-dir        Save best checkpoint here
--plot-dir        Save loss/accuracy curve PNG here
--config          YAML config file
--wandb           Enable W&B logging
```

### `train-reg` — graph regression

```
--dataset         zinc | qm9 | ogbg-molesol | ogbg-molfreesolv (default: zinc)
--source          builtin | ogb (default: builtin)
--target          Target index for QM9 (0–18, default: 7)
--model           gin | gine | gcn | sage | gat (default: gin)
--pooling         sum | mean | max (default: sum)
--dropout         0.0 recommended for regression (default: 0.0)
--lr              Learning rate (default: 1e-3)
--epochs          Training epochs (default: 300)
--patience        Early stopping patience (default: 50)
--hidden-channels Hidden dimension (default: 64)
--num-layers      Number of conv layers (default: 5)
```

### `baseline` — classical baselines

```
--task    graph-cls | graph-reg
--method  wl-svm | rf  (graph-cls)  /  wl-svr | rf  (graph-reg)
--dataset TUDataset name for graph-cls (default: MUTAG)
--wl-h    WL iterations (default: 5)
--folds   K-fold CV folds for graph-cls (default: 10)
```

---

## Repository Structure

```
gnn-lab/
├── main.py
├── pyproject.toml
├── configs/
│   ├── mutag.yaml
│   └── proteins.yaml
└── src/gnn_lab/
    ├── cli.py          # Subcommand dispatcher
    ├── model.py        # GIN, GINE, GCN, GraphSAGE, GAT
    ├── train.py        # Training loops
    ├── dataset.py      # Dataset loaders
    ├── baselines.py    # WL-SVM/SVR and RF baselines
    └── tasks/
        ├── graph_cls.py
        └── regression.py
```

---

## References

- **GIN / GINE**: Xu et al. (2019) *How Powerful are Graph Neural Networks?*
- **GCN**: Kipf & Welling (2017) *Semi-Supervised Classification with Graph Convolutional Networks*
- **GraphSAGE**: Hamilton et al. (2017) *Inductive Representation Learning on Large Graphs*
- **GAT**: Veličković et al. (2018) *Graph Attention Networks*
- **OGB**: Hu et al. (2020) *Open Graph Benchmark: Datasets for Machine Learning on Graphs*
