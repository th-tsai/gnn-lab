# gnn-lab — Graph ML Benchmarks

Graph ML benchmarks across three task types — **graph classification**, node classification (Phase 8), and graph regression (Phase 9) — using five message-passing architectures: **GIN**, **GINE**, **GCN**, **GraphSAGE**, and **GAT**, evaluated with rigorous 10-fold cross-validation.

---

## Results

10-fold stratified CV, best-val-accuracy selection, `ReduceLROnPlateau` scheduler, gradient clipping 1.0.  
Hardware: NVIDIA RTX 5070 Ti Laptop GPU.

| Dataset     | GIN          | GINE            | GCN             | GraphSAGE       | GAT          |
| ----------- | ------------ | --------------- | --------------- | --------------- | ------------ |
| MUTAG       | 85.6 ± 3.6%  | **86.1 ± 5.4%** | 76.7 ± 10.5%    | 79.7 ± 6.1%     | 75.0 ± 8.8%  |
| PROTEINS    | 63.0 ± 4.9%  | —               | **68.1 ± 6.1%** | 67.1 ± 3.4%     | 64.4 ± 5.4%  |
| IMDB-BINARY | 70.9 ± 4.2%  | —               | 60.0 ± 7.2%     | **74.3 ± 4.5%** | 69.7 ± 2.9%  |
| ENZYMES     | 17.0 ± 1.0%† | —               | 29.2 ± 8.4%     | **33.3 ± 7.6%** | 19.8 ± 4.9%† |
| NCI1        | 53.9 ± 5.3%† | —               | 64.3 ± 6.2%     | **69.5 ± 5.3%** | 50.0 ± 0.2%† |

† Collapsed to near-random (random chance: 16.7% for ENZYMES, 50% for NCI1).  
GINE requires edge features — only MUTAG carries them.

### WL subtree kernel baseline

Classical WL graph kernel + SVM (10-fold CV, h=5 iterations), no neural network.

| Dataset     | WL-SVM      |
| ----------- | ----------- |
| MUTAG       | 82.4 ± 6.4% |
| PROTEINS    | 75.9 ± 4.6% |
| IMDB-BINARY | 71.4 ± 4.9% |

### Key observations

- **MUTAG** — GINE (86.1%) edges out GIN (85.6%): bond-type edge features provide a small but consistent benefit. Both beat WL-SVM (82.4%), confirming that learned representations capture structure beyond the 1-WL test.
- **PROTEINS** — WL-SVM (75.9%) outperforms every GNN (best: GCN 68.1%). Protein graphs are well-described by degree histograms; deep message passing adds no benefit here with default hyperparameters.
- **IMDB-BINARY** — GraphSAGE (74.3%) leads, narrowly beating WL-SVM (71.4%). GCN struggles most, consistent with degree-normalised aggregation losing information on dense social graphs.
- **ENZYMES / NCI1** — GIN and GAT collapse to random chance with default `lr=0.01`. GIN's wide JK-cat classifier head (320 input dims) combined with a high learning rate causes early divergence on harder, multi-class, or large datasets. GraphSAGE is the most robust model across all five datasets. Run `hparam_search.py` to find per-dataset optimal hyperparameters.

---

## Installation

Requires Python 3.13+ and a CUDA-capable GPU (CPU works too, but is slower).

```bash
# Clone and enter
git clone https://github.com/th-tsai/gnn-graph-classification
cd gnn-graph-classification

# Install (GPU — CUDA 12.8)
uv sync

# Install (CPU only)
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev]"
```

---

## Quick Start

Train a single model with a simple 80/10/10 split:

```bash
# GIN on MUTAG (default)
uv run main.py train

# GAT on PROTEINS with JK-concatenation, save checkpoint and curves
uv run main.py train --model gat --dataset PROTEINS --jk cat \
    --save-dir checkpoints/ --plot-dir plots/

# GINE on MUTAG (uses bond-type edge features)
uv run main.py train --model gine --dataset MUTAG

# GCN with early stopping and mixed precision
uv run main.py train --model gcn --patience 20 --amp

# Load hyperparameters from a YAML config
uv run main.py train --config configs/proteins.yaml
```

Run the full 10-fold benchmark:

```bash
uv run main.py benchmark                                      # default datasets + models
uv run main.py benchmark --datasets MUTAG --models gin gat   # subset
uv run main.py benchmark --datasets MUTAG PROTEINS IMDB-BINARY ENZYMES NCI1 \
    --models gin gine gcn sage gat                            # full run
```

Compare against the WL graph kernel baseline:

```bash
uv run main.py wl --datasets MUTAG PROTEINS IMDB-BINARY
```

Run hyperparameter search with Optuna:

```bash
uv add optuna   # install once
uv run main.py hparam --model gin --dataset MUTAG --n-trials 50
```

Explain a prediction with GNNExplainer:

```bash
# First save a checkpoint
uv run main.py train --model gin --dataset MUTAG --save-dir checkpoints/
# Then explain graph 0
uv run main.py explain --checkpoint checkpoints/MUTAG_gin_best.pt \
    --dataset MUTAG --model gin --graph-idx 0 --out-dir explanations/
```

Explore interactively:

```bash
jupyter notebook notebooks/explore.ipynb
```

Log to Weights & Biases:

```bash
uv add wandb
wandb login
uv run main.py train --dataset PROTEINS --model gin --wandb
```

---

## Datasets

Downloaded automatically from the [TU Dortmund benchmark collection](https://chrsmrrs.github.io/datasets/) on first run and cached under `data/`. Datasets without node features (e.g. IMDB-BINARY) are automatically augmented with one-hot degree encodings.

| Dataset     | Graphs | Classes | Avg nodes | Avg edges | Node features  | Source |
| ----------- | ------ | ------- | --------- | --------- | -------------- | ------ |
| MUTAG       | 188    | 2       | 17.9      | 19.8      | 7 (atom type)  | [1]    |
| PROTEINS    | 1,113  | 2       | 39.1      | 72.8      | 3              | [2]    |
| IMDB-BINARY | 1,000  | 2       | 19.8      | 96.5      | degree (auto)  | [3]    |
| ENZYMES     | 600    | **6**   | 32.6      | 62.1      | 3              | [2]    |
| NCI1        | 4,110  | 2       | 29.9      | 32.3      | 37 (atom type) | [4]    |

All TU datasets are released for academic use under the terms described in
[Morris et al., 2020](https://arxiv.org/abs/2007.08663). Individual dataset citations:

[1] Debnath et al. (1991) — MUTAG  
[2] Borgwardt et al. (2005) — PROTEINS, ENZYMES  
[3] Yanardag & Vishwanathan (2015) — IMDB-BINARY  
[4] Wale et al. (2008) — NCI1

---

## Architecture

All models share the same two-layer MLP classifier head. They differ in their graph convolution operator and readout strategy.

| Model     | Aggregation         | Default readout | JK support   | Edge features |
| --------- | ------------------- | --------------- | ------------ | ------------- |
| GIN       | Sum + learnable ε   | Sum (JK-cat)    | Fixed cat    | No (→ GINE)   |
| GINE      | Sum + edge features | Sum (JK-cat)    | Fixed cat    | Yes           |
| GCN       | Normalised mean     | Mean            | last/cat/max | No            |
| GraphSAGE | Concat + mean       | Mean            | last/cat/max | No            |
| GAT       | Learned attention   | Mean            | last/cat/max | No            |

### Parameter counts (hidden=64, layers=5, MUTAG in_channels=7, classes=2)

| Model     | Parameters |
| --------- | ---------- |
| GCN       | ~22 K      |
| GraphSAGE | ~39 K      |
| GIN       | ~59 K      |
| GINE      | ~61 K      |
| GAT (h=4) | ~75 K      |

Counts scale with `in_channels` (varies per dataset) and `hidden_channels²`. Run
`uv run main.py train` to see the exact count for any configuration.

### GIN — Graph Isomorphism Network
Based on [Xu et al., 2019](https://arxiv.org/abs/1810.00826). Uses a learnable
epsilon and an MLP at each layer to maximally distinguish non-isomorphic graphs.
Readout concatenates global-sum-pooled representations from **every layer**
(Jumping Knowledge), giving the final graph embedding sensitivity to structure
at multiple scales.

```
for each layer k:
    h_v^k = MLP( (1 + ε) · h_v^(k-1)  +  Σ_{u ∈ N(v)} h_u^(k-1) )
    r^k   = Σ_v h_v^k          ← per-layer graph readout

graph_embedding = concat(r^1, ..., r^K)  →  MLP  →  logits
```

### GINE — GIN with Edge Features
Extends GIN to use edge features ([Hu et al., 2020](https://arxiv.org/abs/1905.12265)).
MUTAG has 4-dim bond-type features that vanilla GIN discards; GINE uses them.

```
h_v^k = MLP( (1 + ε) · h_v^(k-1)  +  Σ_{u ∈ N(v)} ReLU( h_u^(k-1) + W_e · e_{uv} ) )
```

### GCN — Graph Convolutional Network
Based on [Kipf & Welling, 2017](https://arxiv.org/abs/1609.02907). Symmetric
degree-normalised aggregation with BatchNorm after each layer. Supports
Jumping Knowledge via `--jk`.

### GraphSAGE
Based on [Hamilton et al., 2017](https://arxiv.org/abs/1706.02216). Concatenates
a node's own embedding with the mean of its neighbours' embeddings. BatchNorm
after each layer; supports `--jk`.

### GAT — Graph Attention Network
Based on [Veličković et al., 2018](https://arxiv.org/abs/1710.10903). Replaces
fixed normalisation with learned per-edge attention weights. Multi-head
attention with `concat=False` keeps output dimension constant at
`hidden_channels`. Use `explain.py` to visualise which edges receive high
attention. Supports `--jk`.

---

## CLI Reference

### `train` subcommand (`uv run main.py train`)

| Flag                | Default | Description                                               |
| ------------------- | ------- | --------------------------------------------------------- |
| `--dataset`         | `MUTAG` | TUDataset name (`MUTAG`, `PROTEINS`, `IMDB-BINARY`, …)    |
| `--model`           | `gin`   | Architecture: `gin`, `gine`, `gcn`, `sage`, `gat`         |
| `--hidden-channels` | `64`    | Width of hidden layers                                    |
| `--num-layers`      | `5`     | Number of message-passing layers                          |
| `--dropout`         | `0.5`   | Dropout rate in the classifier head                       |
| `--lr`              | `0.01`  | Adam learning rate                                        |
| `--epochs`          | `100`   | Training epochs                                           |
| `--batch-size`      | `32`    | Graphs per mini-batch                                     |
| `--seed`            | `42`    | Random seed (also sets cudnn deterministic)               |
| `--device`          | auto    | Force device: `cpu`, `cuda`, `cuda:1`, `mps`              |
| `--pooling`         | auto    | Readout: `sum`, `mean`, `max` (default: sum for GIN/GINE) |
| `--jk`              | `last`  | Jumping Knowledge for GCN/SAGE/GAT: `last`, `cat`, `max`  |
| `--heads`           | `4`     | Attention heads (GAT only)                                |
| `--patience`        | `0`     | Early stopping patience; 0 = disabled                     |
| `--amp`             | off     | Mixed-precision training (CUDA only)                      |
| `--grad-clip`       | `1.0`   | Max gradient norm for clipping (0 = disabled)             |
| `--save-dir`        | —       | Directory to save best-val checkpoint (`.pt`)             |
| `--plot-dir`        | —       | Directory to save loss/accuracy curve PNG                 |
| `--config`          | —       | Path to YAML config file                                  |
| `--wandb`           | off     | Enable Weights & Biases logging (`uv add wandb` first)    |

### `benchmark` subcommand (`uv run main.py benchmark`)

Same hyperparameter flags as `train`, plus:

| Flag          | Default                      | Description                                                                               |
| ------------- | ---------------------------- | ----------------------------------------------------------------------------------------- |
| `--datasets`  | `MUTAG PROTEINS IMDB-BINARY` | Datasets to benchmark                                                                     |
| `--models`    | `gin gcn sage gat`           | Models to benchmark                                                                       |
| `--epochs`    | per-dataset                  | Override epochs (defaults: 100 / 100 / 100 / 200 / 300 for MUTAG / PROTEINS / IMDB / ENZYMES / NCI1) |
| `--folds`     | `10`                         | CV folds                                                                                  |
| `--dropout`   | `0.5`                        | Dropout rate in the classifier head                                                       |
| `--grad-clip` | `1.0`                        | Max gradient norm for clipping (0 = disabled)                                             |
| `--out`       | `results/results.json`       | Output JSON path                                                                          |

### YAML configs

All CLI flags can be set in a YAML file. CLI flags take precedence over config values.

```yaml
# configs/mutag.yaml
dataset: MUTAG
model: gin
hidden_channels: 64
num_layers: 5
dropout: 0.5
lr: 0.01
epochs: 100
```

```bash
uv run main.py train --config configs/mutag.yaml --epochs 200   # override epochs
```

Pre-made configs: `configs/mutag.yaml`, `proteins.yaml`, `imdb.yaml`, `enzymes.yaml`, `nci1.yaml`.

---

## Key Takeaways for Real-World GNN Application

Lessons learned from benchmarking five architectures across five datasets.

**1. Always run a classical baseline first**  
WL-SVM beat every GNN on PROTEINS without a GPU, in seconds. Before investing in deep learning, check if your graph's signal lives in simple structural features like degree histograms. If a kernel SVM matches your GNN, the dataset doesn't need deep learning.

**2. Theoretical expressiveness ≠ practical performance**  
GIN is provably the most expressive model here, yet it collapsed on ENZYMES and NCI1 while GCN and SAGE trained fine. Expressiveness is a ceiling, not a guarantee — training dynamics matter just as much as architecture.

**3. Hyperparameters are dataset-specific, not model-specific**  
`lr=0.01` worked on MUTAG/PROTEINS/IMDB but destroyed GIN and GAT on harder datasets. There is no universal learning rate. Always tune per dataset, especially when dataset size, number of classes, or graph density changes significantly.

**4. Check for collapse before trusting results**  
GIN on ENZYMES returned `16.7 ± 0.0%` — exactly random chance with zero variance. Without knowing the random baseline (1/6 = 16.7%), that number looks like a real result. Always compute the majority-class baseline and check if std ≈ 0, which is a collapse signature.

**5. Simpler models are more robust starting points**  
GraphSAGE was the most consistent model across all 5 datasets. In production, a model that trains reliably and degrades gracefully beats a theoretically superior model that randomly collapses. Start simple, add complexity only when you have evidence it helps.

**6. Use edge features when you have them**  
GINE slightly outperformed GIN on MUTAG (86.1% vs 85.6%) by using bond-type features that GIN discards. In real molecular, knowledge-graph, or road-network problems, edge attributes often carry critical domain information — don't throw them away.

**7. Training budget should scale with dataset size**  
100 epochs was fine for MUTAG (188 graphs) but completely insufficient for NCI1 (4,110 graphs). The scheduler also needs to match — a step decay at epoch 50 is catastrophic for a dataset that needs 300 epochs. Use `ReduceLROnPlateau` so the schedule adapts to actual convergence.

**8. High variance is a red flag, not just low accuracy**  
GAT on MUTAG: 75.0 ± 8.8%. The ±8.8% means results swing wildly across folds — the model is sensitive to which graphs end up in the training set. In deployment, that means unpredictable behaviour on new data. Prefer models with low std even if mean accuracy is slightly lower.

---

## Theory

`THEORY.md` explains the expressiveness hierarchy from first principles:

- **§1** The Weisfeiler-Lehman test and its limitations
- **§2** Why GIN achieves 1-WL expressiveness (and GCN/SAGE do not)
- **§3–5** GCN normalisation, GraphSAGE, GAT attention
- **§6** GINE edge features
- **§7** Jumping Knowledge variants
- **§8** Recommended reading order

---

## Project Structure

```
gnn-lab/
├── src/
│   └── gnn_lab/
│       ├── __init__.py
│       ├── cli.py              # Subcommand dispatcher (train/benchmark/wl/explain/hparam)
│       ├── model.py            # GIN, GINE, GCN, GraphSAGE, GAT + get_model() factory
│       ├── dataset.py          # TUDataset loading, k-fold and simple splits
│       ├── train.py            # train_epoch(), evaluate(), evaluate_metrics()
│       ├── main.py             # train subcommand (early stopping, AMP, plots, F1)
│       ├── benchmark.py        # benchmark subcommand (10-fold CV across datasets × models)
│       ├── wl_kernel.py        # wl subcommand (WL subtree kernel + SVM baseline)
│       ├── hparam_search.py    # hparam subcommand (Optuna hyperparameter search)
│       └── explain.py          # explain subcommand (GNNExplainer attribution)
├── main.py                     # 3-line entry-point wrapper
├── THEORY.md                   # Theory doc: WL test, expressiveness hierarchy
├── result/
│   └── results.json            # GNN benchmark results (all models × all 5 datasets)
├── configs/                    # YAML hyperparameter configs
│   ├── mutag.yaml
│   ├── proteins.yaml
│   ├── imdb.yaml
│   ├── enzymes.yaml
│   └── nci1.yaml
├── notebooks/
│   └── explore.ipynb           # Dataset stats, graph visualisation, training curves
└── tests/
    └── test_smoke.py           # Forward pass, k-fold partition, one training epoch
```

Linting runs locally via `ruff check src/ tests/`. No CI workflow is included.

---

## References

- Xu et al. (2019) — [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826)
- Kipf & Welling (2017) — [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907)
- Hamilton et al. (2017) — [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216)
- Veličković et al. (2018) — [Graph Attention Networks](https://arxiv.org/abs/1710.10903)
- Xu et al. (2018) — [Representation Learning on Graphs with Jumping Knowledge Networks](https://arxiv.org/abs/1806.03536)
- Hu et al. (2020) — [Strategies for Pre-training Graph Neural Networks](https://arxiv.org/abs/1905.12265)
- Morris et al. (2020) — [TUDataset: A collection of benchmark datasets for learning with graphs](https://arxiv.org/abs/2007.08663)
