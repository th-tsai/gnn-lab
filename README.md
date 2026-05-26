# gnn-lab

A self-contained research laboratory for graph neural network experiments, covering seven task families:

- **Graph classification** — TU benchmarks (MUTAG, PROTEINS, IMDB-B, ENZYMES, NCI1) and OGB
- **Node classification** — transductive (Cora, Citeseer, PubMed) and large-scale (ogbn-arxiv)
- **Graph regression** — molecular property prediction (ZINC, QM9, ogbg-molesol)
- **Edge regression** — collaboration-network edge-weight prediction (ogbl-collab)
- **Link prediction** — existence prediction over OGB link datasets (ogbl-collab, ogbl-ddi)
- **Graph anomaly detection** — unsupervised (GAE) and semi-supervised (IsoForest) on Elliptic, YelpChi, Amazon
- **Representation learning** — Node2Vec and Graph2Vec for unsupervised node/graph embeddings

Each task has its own training script, a matching set of classical baselines, and the same five GNN architectures (GIN, GINE, GCN, GraphSAGE, GAT). All results follow the diagnostic checklist in `PLAYBOOK.md`. Intentionally unimplemented task types (temporal graphs, KG completion, graph generation, etc.) are documented in `TAXONOMY.md`.

---

## Installation

Requires Python ≥ 3.10 and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/your-handle/gnn-lab
cd gnn-lab
uv sync          # creates .venv and installs all dependencies
```

Optional extras:

```bash
uv add ogb           # OGB datasets (ogbn-arxiv, ogbg-molesol, ogbl-collab, …)
uv add karateclub    # Graph2Vec baseline
uv add wandb         # Weights & Biases experiment tracking
```

---

## Quick Start

All commands go through the dispatcher at `main.py`:

```
uv run main.py <command> [args...]
```

### Graph classification

```bash
# Single training run
uv run main.py train --dataset MUTAG --model gin --epochs 100

# 10-fold cross-validation benchmark
uv run main.py benchmark --datasets MUTAG PROTEINS IMDB-BINARY ENZYMES NCI1 \
    --models gin gcn sage gat --out result/results_v2.json
```

### Node classification

```bash
# Transductive — Cora with GCN (2 layers avoids over-smoothing)
uv run main.py train-node --dataset Cora --model gcn --num-layers 2

# Transductive — Citeseer or PubMed
uv run main.py train-node --dataset Citeseer --model sage --num-layers 2

# Large-scale OGB node classification
uv run main.py train-node --dataset ogbn-arxiv --model sage --num-layers 3 --source ogbn

# Inductive — GNNBenchmark (CLUSTER, PATTERN)
uv run main.py train-node --dataset CLUSTER --model gin --source benchmark
```

### Graph regression

```bash
# ZINC subset (standard benchmark; GIN with sum-pool is the reference)
uv run main.py train-reg --dataset zinc --model gin --epochs 300

# QM9 molecular properties (target 7 = internal energy U0)
uv run main.py train-reg --dataset qm9 --target 7 --model gin

# OGB molecular regression
uv run main.py train-reg --dataset ogbg-molesol --source ogb --model gin
```

### Edge regression

```bash
# ogbl-collab: predict edge weights (co-authorship counts)
uv run main.py train-edge-reg --dataset ogbl-collab --model sage
uv run main.py train-edge-reg --dataset ogbl-collab --model gcn --num-layers 3
```

### Link prediction

```bash
# ogbl-collab: predict new co-authorship edges (Hits@50)
uv run main.py train-link --dataset ogbl-collab --model sage --num-layers 3

# ogbl-ddi: drug-drug interaction link prediction (Hits@20)
uv run main.py train-link --dataset ogbl-ddi --model gin --num-layers 3
```

### Graph anomaly detection

```bash
# GAE reconstruction approach (unsupervised)
uv run main.py anomaly --dataset elliptic --approach gae

# GNN + IsolationForest (semi-supervised)
uv run main.py anomaly --dataset elliptic --approach isoforest

# PYGOD datasets (requires: uv add pygod)
uv run main.py anomaly --dataset yelpchi --approach gae
uv run main.py anomaly --dataset amazon --approach isoforest
```

### Representation learning

```bash
# Node2Vec embeddings → LogReg evaluation + t-SNE plot
uv run main.py node-emb --dataset Cora
uv run main.py node-emb --dataset CiteSeer --embedding-dim 64 --walk-length 20

# Graph2Vec embeddings → SVC k-fold + t-SNE plot (requires: uv add karateclub)
uv run main.py graph-emb --dataset MUTAG
uv run main.py graph-emb --dataset PROTEINS --dimensions 64
```

### Classical baselines

```bash
# Graph classification baselines
uv run main.py baseline --method feature-mlp --dataset MUTAG
uv run main.py baseline --method graph-stats-rf --dataset PROTEINS
uv run main.py baseline --method graph2vec --dataset MUTAG        # requires karateclub

# Node classification baselines (Planetoid)
uv run main.py baseline --method node-mlp --dataset Cora
uv run main.py baseline --method label-prop --dataset Cora
uv run main.py baseline --method node2vec-lr --dataset Cora       # structure-only
uv run main.py baseline --method correct-and-smooth --dataset Cora

# Graph regression baselines (ZINC)
uv run main.py baseline --method reg-mean --dataset zinc
uv run main.py baseline --method reg-feature-mlp --dataset zinc
uv run main.py baseline --method reg-graph-stats-rf --dataset zinc
uv run main.py baseline --method reg-morgan-fp-rf --dataset zinc  # requires rdkit

# Edge regression baselines (ogbl-collab)
uv run main.py baseline --method edge-mean --dataset ogbl-collab
uv run main.py baseline --method edge-dot --dataset ogbl-collab

# Link prediction baselines (ogbl-collab)
uv run main.py baseline --method link-cn --dataset ogbl-collab    # Common Neighbours
uv run main.py baseline --method link-aa --dataset ogbl-collab    # Adamic-Adar
uv run main.py baseline --method link-ra --dataset ogbl-collab    # Resource Allocation
uv run main.py baseline --method link-node2vec --dataset ogbl-collab  # Node2Vec dot
```

---

## Supported Datasets

### Graph classification — TU Benchmarks

| Dataset | Graphs | Avg nodes | Avg edges | Classes | Node features |
|---------|--------|-----------|-----------|---------|---------------|
| MUTAG | 188 | 17.9 | 19.8 | 2 | 7 (atom type) |
| PROTEINS | 1,113 | 39.1 | 72.8 | 2 | 3 (continuous) |
| IMDB-BINARY | 1,000 | 19.8 | 96.5 | 2 | none (degree) |
| ENZYMES | 600 | 32.6 | 62.1 | 6 | 3 (continuous) |
| NCI1 | 4,110 | 29.9 | 32.3 | 2 | 37 (atom type) |

> **IMDB-BINARY** has no node features; a one-hot degree encoding is applied automatically.

#### MUTAG

**Domain:** Chemical mutagenicity — predicting whether a nitroaromatic compound causes DNA mutations in bacteria (Ames test).
**Nodes:** Heavy atoms (7 atom types: C, N, O, F, I, Cl, Br encoded as one-hot).
**Edges:** Chemical bonds; 4-dimensional one-hot edge features encode bond type (single, double, triple, aromatic).
**Task:** Binary classification — mutagenic vs. non-mutagenic. Edge features make MUTAG the canonical test case for GINE over GIN.
**Why it's hard:** Only 188 graphs; high variance across 10-fold runs (GAT std ~8%). Mutagenicity correlates with specific substructures (NO₂ groups), so models that focus on the right local patterns win.

#### PROTEINS

**Domain:** Bioinformatics — enzyme function classification from protein secondary structure graphs.
**Nodes:** Secondary structure elements (helices, sheets, turns); 3-dimensional continuous features represent biochemical properties.
**Edges:** Spatial proximity between secondary structure elements (within 6Å).
**Task:** Binary classification — enzyme vs. non-enzyme.
**Why it's hard:** Continuous node features degrade WL hashing (near-unique labels per node). This is why WL-SVM beats GNNs here despite being simpler: the kernel compares structural patterns, not feature magnitudes. GNNs need more tuning to overcome this.

#### IMDB-BINARY

**Domain:** Social networks — actor collaboration networks extracted from IMDb.
**Nodes:** Actors who appeared in a movie; no original features (degree-based one-hot applied automatically).
**Edges:** Co-appearance in the same movie.
**Task:** Binary classification — comedy vs. action film genre.
**Why it's hard:** No node features, only structure. GCN's degree normalisation on these dense ego-networks (avg degree ~10) attenuates high-degree nodes excessively, which hurts performance. GIN's sum aggregation is theoretically better suited here.

#### ENZYMES

**Domain:** Bioinformatics — enzyme classification by Enzyme Commission (EC) number.
**Nodes:** Same format as PROTEINS — secondary structure elements with 3-dim continuous features.
**Edges:** Spatial proximity.
**Task:** 6-class classification into EC top-level categories (oxidoreductases, transferases, hydrolases, lyases, isomerases, ligases).
**Why it's hard:** 6 classes with only 600 graphs (100 per class). GIN and GAT collapse to the majority class at `lr=0.01` — a known failure mode documented in `DIAGNOSES.md`. Use `lr=1e-3` or run `uv run main.py hparam --dataset ENZYMES --model gin`.

#### NCI1

**Domain:** Chemoinformatics — anti-cancer activity screening of chemical compounds.
**Nodes:** Atoms (37 atom types as one-hot node features, the largest feature space in this benchmark set).
**Edges:** Chemical bonds (no edge features).
**Task:** Binary classification — active vs. inactive against a specific cancer cell line.
**Why it's hard:** Largest dataset here (4,110 graphs), but GAT collapses to predicting the majority class with near-zero standard deviation at `lr=0.01`. GIN with `lr=1e-3` is the most reliable model. The rich atom-type features (37 dims) make WL-SVM competitive because one-hot inputs map cleanly to WL initial labels.

### Node classification

| Dataset | Nodes | Edges | Classes | Split type |
|---------|-------|-------|---------|------------|
| Cora | 2,708 | 5,429 | 7 | Transductive (fixed masks) |
| Citeseer | 3,327 | 4,732 | 6 | Transductive (fixed masks) |
| PubMed | 19,717 | 44,338 | 3 | Transductive (fixed masks) |
| ogbn-arxiv | 169,343 | 1,166,243 | 40 | OGB canonical split |
| CLUSTER | 12,000 graphs | — | 6 | Inductive, GNNBenchmark |
| PATTERN | 14,000 graphs | — | 2 | Inductive, GNNBenchmark |

#### Cora

**Domain:** Academic citation — predicting research area of machine learning papers.
**Nodes:** Papers (1,433-dim bag-of-words feature vector).
**Edges:** Citation links (undirected).
**Task:** 7-class classification into ML subfields (Case-Based, Genetic Algorithms, Neural Networks, Probabilistic Methods, Reinforcement Learning, Rule Learning, Theory).
**Why it's hard:** The fixed train/val/test split provides only 20 labeled nodes per class (140 total) for training. Models must generalize from these 140 examples to 2,708 total nodes. GCN with 2 layers is the reference; more layers over-smooth.

#### ogbn-arxiv

**Domain:** Academic citation — predicting arXiv subject category of CS papers.
**Nodes:** Papers (128-dim averaged word2vec features from title + abstract).
**Edges:** Directed citation links (treated as undirected for message passing). Edges are temporally ordered — the OGB split is year-based (train: ≤2017, val: 2018, test: 2019) to prevent data leakage.
**Task:** 40-class classification into arXiv CS subcategories (cs.AI, cs.LG, cs.CV, …).
**Why it's hard:** 169K nodes and 40 classes makes this a large-scale semi-supervised task. GraphSAGE with neighbor sampling is preferred over full-graph GCN for memory efficiency. 2–3 layers is optimal — more layers over-smooth the 40-class boundary.

#### CLUSTER

**Domain:** Synthetic — predicting community membership in stochastic block model graphs.
**Nodes:** Random features; class = which SBM block the node belongs to.
**Edges:** SBM-generated intra-community (dense) and inter-community (sparse) edges.
**Task:** 6-class node classification into cluster membership (inductive — multiple graphs).
**Why it's hard:** Inductive setting with multiple graphs requires models to generalize community structure, not memorize. GIN with sum aggregation is theoretically optimal for distinguishing community structure.

### Graph regression

| Dataset | Graphs | Target | Metric |
|---------|--------|--------|--------|
| ZINC (subset) | 12,000 | Penalized logP | MAE |
| QM9 | 130,831 | 19 quantum chemistry properties | MAE |
| ogbg-molesol | 1,128 | Aqueous solubility (log mol/L) | RMSE |
| ogbg-molfreesolv | 642 | Hydration free energy (kcal/mol) | RMSE |

> ZINC subset uses canonical train/val/test splits (10k/1k/1k).
> QM9: specify target with `--target N` (0–18). Target 7 (U0) is the most commonly reported.

#### ZINC (subset)

**Domain:** Chemoinformatics — predicting penalized logP (drug-likeness proxy) for small molecules.
**Nodes:** Heavy atoms (21-dim one-hot atom type + degree encoding); **Edges:** Chemical bonds (4-dim one-hot bond type). GINE is preferred over GIN because edge features carry bond type information that directly impacts logP.
**Task:** Scalar regression; MAE < 0.25 is considered competitive with published GNN results.
**Why it's hard:** Penalized logP correlates with ring structures and long chains. A GNN must count specific substructures — exactly the expressiveness that GIN (sum aggregation, JK-cat) is designed for. Mean-pool baselines score ~0.8 MAE; GIN should reach ~0.3–0.4 MAE with default settings.

#### ogbg-molesol

**Domain:** Molecular property prediction — aqueous solubility (ESOL dataset) for drug design.
**Nodes/Edges:** 9-dim atom features, 3-dim bond features (OGB format).
**Task:** Scalar regression; RMSE is the OGB-canonical metric. Best published GNNs score ~1.0 RMSE.
**Why it's hard:** Only 1,128 molecules — small dataset prone to overfitting. Morgan fingerprint + RF baselines are competitive (~1.1 RMSE); GNNs need careful dropout tuning to beat them.

### Edge regression

| Dataset | Nodes | Edges | Target | Metric |
|---------|-------|-------|--------|--------|
| ogbl-collab | 235,868 | 1,285,465 | Co-authorship count | MAE, RMSE |
| MovieLens100K | 1,682 users+movies | 100,000 ratings | Rating (1–5) | MAE, RMSE |

> ogbl-collab is an undirected collaboration network; each edge weight is the number of papers co-authored between two researchers. Only two datasets are implemented here because bipartite edge regression (MovieLens) requires a heterogeneous GNN extension (`HeteroConv`) for best results — the homogeneous GNN used here treats user and movie nodes as the same type.

### Link prediction

| Dataset | Nodes | Edges | Metric | Notes |
|---------|-------|-------|--------|-------|
| ogbl-collab | 235,868 | 1,285,465 | Hits@50 | Undirected; year and weight per edge |
| ogbl-ddi | 4,267 | 1,334,889 | Hits@20 | Drug-drug interaction; no node features |

> **ogbl-collab**: Co-authorship network. Edge = two researchers co-authored ≥1 paper. Evaluation uses OGB-provided hard negatives (pre-sampled year-filtered edges not in training set), making this a rigorous benchmark — inflate-free unlike random negatives.
>
> **ogbl-ddi**: Drug-drug interaction network. No native node features; a one-hot degree encoding is applied. Higher connectivity makes this harder for heuristic baselines (Common Neighbours, Adamic-Adar) and more suited to learned embeddings.
>
> **Negative sampling note:** Training uses random negatives; evaluation uses OGB hard negatives when available. Random negatives give inflated Hits@K. Always compare using the OGB split — see PITFALLS.md #10.

### Graph anomaly detection

| Dataset | Nodes | Edges | Anomaly rate | Metric | Notes |
|---------|-------|-------|--------------|--------|-------|
| Elliptic (Bitcoin) | 203,769 | 234,355 | ~2% | AUROC, AP | 49 time steps; used as static snapshot |
| YelpChi | 45,954 | 3,846,979 | ~14% | AUROC, AP | Hotel/restaurant review fraud; requires pygod |
| Amazon | 11,944 | 4,398,392 | ~9% | AUROC, AP | Product review fraud; requires pygod |

> **Elliptic**: Bitcoin transaction graph. Nodes = transactions, edges = payment flows. Labels: 0 = licit, 1 = illicit. ~2% anomaly rate creates severe class imbalance. Nodes with label 2 (unknown) are excluded from evaluation.
>
> **YelpChi / Amazon**: Fraud detection datasets from PYGOD. Anomalous nodes are fake reviewers; connectivity patterns (review bombing, coordinated posting) are the primary discriminative signal — not node features. This is why feature reconstruction (GAE) often underperforms structure-aware approaches on these datasets; see DIAGNOSES.md.

### Representation learning

| Task | Dataset | Evaluation | Notes |
|------|---------|------------|-------|
| Node embeddings | Cora, CiteSeer, PubMed | LogReg accuracy (80/20 split) | Node2Vec; structure-only baseline |
| Graph embeddings | MUTAG, PROTEINS, IMDB-BINARY, ENZYMES, NCI1 | SVC 10-fold CV | Graph2Vec; requires karateclub |

> **Node2Vec** learns node embeddings by optimizing a skip-gram objective on biased random walks (p and q control BFS/DFS trade-off). Evaluation via LogisticRegression on a stratified 80/20 split measures how much structural information is encoded without using any features.
>
> **Graph2Vec** treats rooted subgraphs as "documents" and graphs as "sentences," learning graph-level embeddings unsupervised. Evaluation matches the GNN benchmark setup (SVC 10-fold CV on TU datasets).
>
> **Note:** Representation learning evaluation is downstream accuracy, not intrinsic embedding quality. A high downstream accuracy with a simple linear classifier means the embedding space is linearly separable for the task — exactly the property needed for downstream fine-tuning or retrieval.

---

## Models

### Architecture overview

All five models share a common design pattern:

1. **Message passing**: `L` layers of graph convolution with BatchNorm and ReLU/ELU activation
2. **Jumping Knowledge (JK)**: combine per-layer representations via `"last"`, `"cat"`, or `"max"` aggregation
3. **Task head** (controlled by `output_level`):
   - `"graph"`: global pool → MLP head → class logits or scalar (classification and regression)
   - `"node"`: MLP head applied at node level, no pooling (node classification)
   - `"edge"`: raw JK-aggregated node embeddings; edge scores = dot product of endpoint embeddings

### Architecture table

| Model | Conv type | Default pool | JK | Edge features | Notes |
|-------|-----------|-------------|-----|---------------|-------|
| **GIN** | GINConv + BN | sum | cat (fixed) | no | Max expressiveness (Xu et al. 2019). Always JK-cat. |
| **GINE** | GINEConv | sum | cat (fixed) | yes | GIN + edge features (Hu et al. 2020). Requires `edge_attr`. |
| **GCN** | GCNConv + BN | mean | last | no | Original GCN (Kipf & Welling 2017). |
| **GraphSAGE** | SAGEConv + BN | mean | last | no | Most robust across datasets. Start here. |
| **GAT** | GATConv (concat=False) + BN | mean | last | no | Averaged attention heads; directly comparable to GCN/SAGE. |
| **GAT_paper** | GATConv (concat=True→False) + BN | mean | last | no | Paper-faithful concat heads. Higher capacity, less stable. |

### Output level

The `output_level` argument controls what the model returns:

```python
# Graph-level: pool → MLP → (B, num_classes)
model = get_model("gin", ..., output_level="graph")   # default

# Node-level: MLP at node level → (N, num_classes)
model = get_model("gcn", ..., output_level="node")

# Edge-level: raw node embeddings → (N, hidden_dim * L)
# Edge scores computed externally: dot(emb[src], emb[dst])
model = get_model("sage", ..., output_level="edge")
```

---

## Results (Graph Classification — 10-fold stratified CV)

> Run the benchmark command below to populate this table.

```bash
uv run main.py benchmark \
    --datasets MUTAG PROTEINS IMDB-BINARY ENZYMES NCI1 \
    --models gin gine gcn sage gat \
    --out result/results_v2.json
```

| Dataset | GIN | GINE | GCN | GraphSAGE | GAT |
|---------|-----|------|-----|-----------|-----|
| MUTAG | — | — | — | — | — |
| PROTEINS | — | — | — | — | — |
| IMDB-BINARY | — | — | — | — | — |
| ENZYMES | — | — | — | — | — |
| NCI1 | — | — | — | — | — |

All numbers are mean ± std (%) over 10 folds. GINE is skipped for datasets without edge features.

### WL-SVM reference

```bash
uv run main.py wl --datasets MUTAG PROTEINS IMDB-BINARY ENZYMES NCI1
```

## Results (Node Classification)

> Run to populate:

```bash
uv run main.py train-node --dataset Cora --model gcn
uv run main.py train-node --dataset ogbn-arxiv --model sage --source ogbn --num-layers 3
```

| Dataset | GCN | GraphSAGE | GIN | GAT | Node-MLP | Label-Prop | Node2Vec-LR |
|---------|-----|-----------|-----|-----|----------|------------|-------------|
| Cora | — | — | — | — | — | — | — |
| Citeseer | — | — | — | — | — | — | — |
| PubMed | — | — | — | — | — | — | — |
| ogbn-arxiv | — | — | — | — | — | — | — |

All numbers are test accuracy (%). Node2Vec-LR is structure-only (no node features used).

## Results (Graph Regression)

> Run to populate:

```bash
uv run main.py train-reg --dataset zinc --model gin --epochs 300
uv run main.py baseline --method reg-mean --dataset zinc
```

| Dataset | GIN | GINE | GraphSAGE | Mean baseline | Feature-MLP | Graph-stats-RF |
|---------|-----|------|-----------|---------------|-------------|----------------|
| ZINC (MAE) | — | — | — | — | — | — |
| ogbg-molesol (RMSE) | — | — | — | — | — | — |

Lower is better. GINE uses edge features (bond type); preferred for ZINC.

## Results (Edge Regression — ogbl-collab)

> Run to populate:

```bash
uv run main.py train-edge-reg --dataset ogbl-collab --model sage --num-layers 3
uv run main.py baseline --method edge-mean --dataset ogbl-collab
```

| Model | Test MAE | Test RMSE |
|-------|----------|-----------|
| GraphSAGE | — | — |
| GCN | — | — |
| GIN | — | — |
| Mean baseline | — | — |
| Dot baseline | — | — |

## Results (Link Prediction)

> Run to populate:

```bash
uv run main.py train-link --dataset ogbl-collab --model sage --num-layers 3
uv run main.py baseline --method link-cn --dataset ogbl-collab
```

| Model | ogbl-collab Hits@50 | ogbl-ddi Hits@20 |
|-------|---------------------|------------------|
| GraphSAGE | — | — |
| GCN | — | — |
| GIN | — | — |
| Common Neighbours | — | — |
| Adamic-Adar | — | — |
| Node2Vec dot | — | — |

## Results (Graph Anomaly Detection)

> Run to populate:

```bash
uv run main.py anomaly --dataset elliptic --approach gae
uv run main.py anomaly --dataset elliptic --approach isoforest
```

| Dataset | GAE AUROC | GAE AP | IsoForest AUROC | IsoForest AP |
|---------|-----------|--------|-----------------|--------------|
| Elliptic | — | — | — | — |
| YelpChi | — | — | — | — |
| Amazon | — | — | — | — |

## Results (Representation Learning)

> Run to populate:

```bash
uv run main.py node-emb --dataset Cora
uv run main.py graph-emb --dataset MUTAG
```

| Task | Dataset | Accuracy |
|------|---------|----------|
| Node2Vec → LogReg | Cora | — |
| Node2Vec → LogReg | CiteSeer | — |
| Node2Vec → LogReg | PubMed | — |
| Graph2Vec → SVC | MUTAG | — |
| Graph2Vec → SVC | PROTEINS | — |
| Graph2Vec → SVC | IMDB-BINARY | — |

---

## CLI Reference

### `train` — graph classification

```
uv run main.py train [options]

--dataset         TUDataset name (default: MUTAG)
--model           gin | gine | gcn | sage | gat | gat_paper (default: gin)
--hidden-channels Hidden dimension (default: 64)
--num-layers      Number of conv layers (default: 5)
--dropout         Dropout rate (default: 0.5)
--lr              Learning rate (default: 0.01)
--epochs          Training epochs (default: 100)
--batch-size      Mini-batch size (default: 32)
--pooling         sum | mean | max (default: model-specific)
--jk              last | cat | max  Jumping Knowledge (default: last)
--heads           Attention heads for GAT (default: 4)
--patience        Early stopping patience, 0=off (default: 0)
--amp             Enable mixed-precision (CUDA only)
--compile         torch.compile the model (reduce-overhead mode)
--grad-clip       Max gradient norm (default: 1.0)
--save-dir        Save best checkpoint here
--plot-dir        Save loss/accuracy curve PNG here
--config          YAML config file (overrides CLI defaults)
--wandb           Enable W&B logging
```

### `train-node` — node classification

```
uv run main.py train-node [options]

--dataset         Cora | Citeseer | PubMed | ogbn-arxiv | CLUSTER | PATTERN
--source          planetoid | ogbn | benchmark (default: planetoid)
--model           gin | gcn | sage | gat | gat_paper (default: gcn)
--num-layers      2–3 recommended for node cls (default: 2)
--epochs          Training epochs (default: 200)
--patience        Early stopping patience (default: 50)
--jk              last | cat | max (default: last)
--hidden-channels Hidden dimension (default: 64)
--dropout         Dropout rate (default: 0.5)
--lr              Learning rate (default: 0.01)
--grad-clip       Max gradient norm (default: 1.0)
```

### `train-reg` — graph regression

```
uv run main.py train-reg [options]

--dataset         zinc | qm9 | ogbg-molesol | ogbg-molfreesolv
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

### `train-edge-reg` — edge regression

```
uv run main.py train-edge-reg [options]

--dataset         ogbl-collab (default)
--model           gin | gcn | sage | gat (default: sage)
--num-layers      3 recommended for ogbl-collab (default: 3)
--epochs          Training epochs (default: 100)
--patience        Early stopping patience (default: 20)
--hidden-channels Hidden dimension (default: 64)
--dropout         Dropout rate (default: 0.0)
--lr              Learning rate (default: 1e-3)
```

### `train-link` — link prediction

```
uv run main.py train-link [options]

--dataset         ogbl-collab | ogbl-ddi (default: ogbl-collab)
--model           gin | gcn | sage | gat (default: sage)
--num-layers      3 recommended (default: 3)
--hidden-channels Hidden dimension (default: 64)
--epochs          Training epochs (default: 100)
--patience        Early stopping patience (default: 20)
--lr              Learning rate (default: 1e-3)
--hits-k          K for Hits@K metric (default: 50 for collab, 20 for ddi)
```

### `anomaly` — graph anomaly detection

```
uv run main.py anomaly [options]

--dataset         elliptic | yelpchi | amazon (default: elliptic)
--approach        gae | isoforest (default: gae)
                  gae: Graph Autoencoder reconstruction (unsupervised)
                  isoforest: GNN embeddings + IsolationForest (semi-supervised)
--model           gin | gcn | sage | gat (default: sage)
--hidden-channels Hidden dimension (default: 64)
--num-layers      Number of conv layers (default: 3)
--epochs          Training epochs for GAE (default: 100)
--lr              Learning rate (default: 1e-3)
```

### `node-emb` — node embedding (Node2Vec)

```
uv run main.py node-emb [options]

--dataset         Cora | CiteSeer | PubMed (default: Cora)
--embedding-dim   Embedding dimension (default: 128)
--walk-length     Random walk length (default: 20)
--context-size    Context window size (default: 10)
--walks-per-node  Walks per node (default: 10)
--epochs          Training epochs (default: 100)
--out-dir         Directory to save embeddings and t-SNE plots (default: result/embeddings)
```

### `graph-emb` — graph embedding (Graph2Vec)

```
uv run main.py graph-emb [options]

--dataset         MUTAG | PROTEINS | IMDB-BINARY | ENZYMES | NCI1 (default: MUTAG)
--dimensions      Embedding dimension (default: 128)
--wl-iterations   WL subtree depth for rooted subgraphs (default: 2)
--epochs          Doc2Vec training epochs (default: 50)
--out-dir         Directory to save embeddings and t-SNE plots (default: result/embeddings)
```

### `benchmark` — 10-fold CV across datasets and models

```
uv run main.py benchmark [options]

--datasets        Space-separated list (default: MUTAG PROTEINS IMDB-BINARY)
--models          Space-separated list (default: gin gcn sage gat)
--epochs          Override per-dataset epoch defaults
--folds           Number of CV folds (default: 10)
--out             Output JSON path (default: result/results.json)
--device          Force device: cpu | cuda | cuda:N
--grad-clip       Max gradient norm (default: 1.0)
```

### `wl` — Weisfeiler-Lehman kernel SVM

```
uv run main.py wl [options]

--datasets        Space-separated list (default: MUTAG PROTEINS IMDB-BINARY)
--h               WL iterations (default: 5)
--out             Output JSON path
```

### `explain` — GNNExplainer attribution

```bash
# First train and checkpoint a model
uv run main.py train --dataset MUTAG --model gin --save-dir checkpoints/

# Then explain any graph by index
uv run main.py explain --checkpoint checkpoints/MUTAG_gin_best.pt \
    --dataset MUTAG --model gin --graph-idx 5 --out-dir explanations/
```

### `hparam` — hyperparameter search

```bash
uv run main.py hparam --dataset ENZYMES --model gin
```

### `baseline` — classical baselines

```
uv run main.py baseline --method <method> --dataset <name>

Graph classification:  feature-mlp | graph-stats-rf | graph2vec
Node classification:   node-mlp | label-prop | node2vec-lr | correct-and-smooth
Graph regression:      reg-mean | reg-feature-mlp | reg-graph-stats-rf | reg-morgan-fp-rf
Edge regression:       edge-mean | edge-dot
Link prediction:       link-cn | link-aa | link-ra | link-node2vec
Anomaly detection:     anomaly-isoforest | anomaly-lof
```

---

## Baseline Matrix

Run all applicable baselines before training any GNN (see `PLAYBOOK.md` for the full diagnostic checklist).

| Task | Floor | Features-only | Structure-only | Features + structure |
|------|-------|---------------|----------------|---------------------|
| Graph cls | Majority class ratio | `feature-mlp` | `wl`, `graph2vec` | `graph-stats-rf` |
| Node cls | Majority class ratio | `node-mlp` | `label-prop`, `node2vec-lr` | `correct-and-smooth` |
| Graph reg | `reg-mean` (train mean) | `reg-feature-mlp` | — | `reg-graph-stats-rf`, `reg-morgan-fp-rf` |
| Edge reg | `edge-mean` (train mean) | `edge-dot` (random emb) | — | — |
| Link pred | Random Hits@K | — | `link-cn`, `link-aa`, `link-ra` | `link-node2vec` |
| Anomaly | AUROC 0.5 (random) | — | `anomaly-isoforest`, `anomaly-lof` | — |

A GNN that doesn't exceed the rightmost column hasn't justified its complexity.

---

## Key Design Decisions

Full rationale in `DECISIONS.md`. Summary:

- **5 conv layers** (graph cls): covers typical 6–10 hop diameter of TU datasets. Reduce to 2–3 for node cls to avoid over-smoothing.
- **64 hidden channels**: balances capacity vs. overfitting on small datasets (MUTAG: 188 graphs).
- **GIN uses sum-pool + JK-cat** (theory-faithful); GCN/SAGE/GAT use mean-pool + JK-last (original papers).
- **ReduceLROnPlateau** (factor=0.5, patience=20): adapts to variable convergence across datasets.
- **Stratified val split** via `train_test_split(..., stratify=...)`: avoids class-imbalanced val sets caused by `StratifiedKFold` index ordering.
- **Test set evaluated once** after training using the best-val checkpoint. Never inside the epoch loop.
- **No extra dropout in GAT's MLP head**: `GATConv(dropout=…)` already applies attention dropout; stacking a second 50% dropout was too aggressive.
- **Regression uses `num_classes=1`** with MSE loss during training and MAE/RMSE for reporting.
- **Edge regression uses `output_level="edge"`**: model returns raw node embeddings; edge scores = dot product of endpoint embeddings.

---

## Known Pitfalls

Full details in `PITFALLS.md`. Top issues:

1. **Majority-class collapse**: GIN on ENZYMES (6 classes) and GAT on NCI1 collapse at `lr=0.01`. Fix: use `lr=1e-3`. Run `uv run main.py hparam --dataset ENZYMES --model gin`.
2. **Non-stratified val split**: `StratifiedKFold` returns class-ordered indices; slicing `[:n_val]` creates a single-class val set. Fixed via `train_test_split(stratify=…)`.
3. **WL on continuous features** (PROTEINS): WL hashing of float vectors produces near-unique initial labels. Increasing `h` doesn't help; discretize features first.
4. **AMP slowdown on small graphs**: for TU datasets (avg 20–40 nodes), AMP conversion overhead exceeds savings. Use `--amp` only on graphs with >100 nodes.
5. **Node cls: too many layers**: 5-layer GCN over-smooths on Cora. Use 2–3 layers for transductive node classification.

---

## Repository Structure

```
gnn-lab/
├── main.py                     # Entry point — runs cli.py dispatcher
├── pyproject.toml              # gnn-lab 0.2.0 package metadata
├── src/gnn_lab/
│   ├── cli.py                  # Subcommand dispatcher
│   ├── model.py                # GIN, GINE, GCN, GraphSAGE, GAT, GAT_paper
│   ├── train.py                # Training loops for all task types
│   ├── dataset.py              # Dataset loaders (TU, Planetoid, OGB, ZINC, QM9, …)
│   ├── benchmark.py            # 10-fold CV benchmark runner
│   ├── baselines.py            # Classical baselines (all task families)
│   ├── wl_kernel.py            # WL-subtree kernel + SVM (scipy.sparse vectorized)
│   ├── explain.py              # GNNExplainer attribution
│   ├── hparam_search.py        # Hyperparameter search (Optuna)
│   └── tasks/
│       ├── graph_cls.py        # Graph classification           (train)
│       ├── node_cls.py         # Node classification            (train-node)
│       ├── regression.py       # Graph regression               (train-reg)
│       ├── edge_reg.py         # Edge regression                (train-edge-reg)
│       ├── link_pred.py        # Link prediction                (train-link)
│       ├── anomaly.py          # Graph anomaly detection        (anomaly)
│       ├── node_emb.py         # Node2Vec embeddings            (node-emb)
│       └── graph_emb.py        # Graph2Vec embeddings           (graph-emb)
├── notebooks/
│   ├── mutag_eda.ipynb         # Graph classification EDA
│   ├── proteins_eda.ipynb
│   ├── imdb_binary_eda.ipynb
│   ├── enzymes_eda.ipynb
│   ├── nci1_eda.ipynb
│   ├── cora_eda.ipynb          # Node classification EDA
│   ├── ogbn_arxiv_eda.ipynb
│   ├── cluster_eda.ipynb
│   ├── zinc_eda.ipynb          # Graph regression EDA
│   ├── qm9_eda.ipynb
│   ├── ogbg_molesol_eda.ipynb
│   ├── movielens_eda.ipynb     # Edge regression EDA
│   ├── ogbl_collab_eda.ipynb
│   ├── ogbl_collab_link_eda.ipynb  # Link prediction EDA
│   ├── ogbl_ddi_eda.ipynb
│   ├── elliptic_eda.ipynb      # Anomaly detection EDA
│   ├── yelpchi_eda.ipynb
│   └── amazon_fraud_eda.ipynb
├── tests/
│   ├── test_smoke.py           # Integration tests (23 tests)
│   ├── test_dataset.py         # Stratified split tests
│   └── test_wl.py              # WL kernel tests
├── DECISIONS.md                # Architecture and methodology rationale
├── PITFALLS.md                 # Common failure modes and fixes
├── PLAYBOOK.md                 # Step-by-step guide for new experiments
├── DIAGNOSES.md                # Per-dataset underperformance root causes
├── EXPERIMENTS.md              # Experiment templates and results
├── THEORY.md                   # GNN expressiveness theory (WL test, GIN proof)
├── TAXONOMY.md                 # 7 intentionally unimplemented task types
└── CHANGELOG.md                # Version history and benchmark deltas
```

---

## Citation

If you use this codebase, please cite the relevant model papers:

- **GIN / GINE**: Xu et al. (2019) *How Powerful are Graph Neural Networks?*
- **GCN**: Kipf & Welling (2017) *Semi-Supervised Classification with Graph Convolutional Networks*
- **GraphSAGE**: Hamilton et al. (2017) *Inductive Representation Learning on Large Graphs*
- **GAT**: Veličković et al. (2018) *Graph Attention Networks*
- **OGB**: Hu et al. (2020) *Open Graph Benchmark: Datasets for Machine Learning on Graphs*
- **WL kernel**: Shervashidze et al. (2011) *Weisfeiler-Lehman Graph Kernels*
