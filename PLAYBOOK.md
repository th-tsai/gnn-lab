# Graph ML Playbook

A step-by-step guide for applying this codebase to a new graph ML problem.

---

## Section 1: Baseline Matrix

Run all applicable baselines before training any GNN. This table is the checklist.

| Task | Random / majority | Features-only | Structure-only | Features + structure (non-DL) |
| --- | --- | --- | --- | --- |
| **Graph classification** | majority class ratio | `feature-mlp` ([baselines.py](src/gnn_lab/baselines.py)) | `wl` ([wl_kernel.py](src/gnn_lab/wl_kernel.py)); `graph2vec` ([baselines.py](src/gnn_lab/baselines.py)) | `graph-stats-rf` ([baselines.py](src/gnn_lab/baselines.py)) |
| **Node classification** | majority class ratio | `node-mlp` ([baselines.py](src/gnn_lab/baselines.py)) | `label-prop` ([baselines.py](src/gnn_lab/baselines.py)); `node2vec-lr` ([baselines.py](src/gnn_lab/baselines.py)) | `correct-and-smooth` ([baselines.py](src/gnn_lab/baselines.py)) |
| **Graph regression** | `reg-mean` ([baselines.py](src/gnn_lab/baselines.py)) | `reg-feature-mlp` ([baselines.py](src/gnn_lab/baselines.py)) | — | `reg-graph-stats-rf` ([baselines.py](src/gnn_lab/baselines.py)); `reg-morgan-fp-rf` ([baselines.py](src/gnn_lab/baselines.py)) |
| **Edge regression** | `edge-mean` ([baselines.py](src/gnn_lab/baselines.py)) | `edge-dot` ([baselines.py](src/gnn_lab/baselines.py)) | — | TODO: SVD for bipartite/rating graphs |
| **Link prediction** | random Hits@K | — | `link-cn`, `link-aa`, `link-ra` ([baselines.py](src/gnn_lab/baselines.py)) | `link-node2vec` ([baselines.py](src/gnn_lab/baselines.py)) |
| **Anomaly detection** | AUROC 0.5 | — | `anomaly-isoforest`, `anomaly-lof` ([baselines.py](src/gnn_lab/baselines.py)) | — |

### Reading the matrix

- **Random / majority** is the floor. A GNN that barely beats this isn't doing useful work.
- **Features-only** isolates the contribution of features. If this matches the GNN, graph structure isn't helping.
- **Structure-only** isolates the contribution of structure. If this matches the GNN, features aren't helping.
- **Features + structure (non-DL)** is the strongest classical baseline combining both signals. A GNN that doesn't beat this column hasn't justified its complexity.

---

## Section 2: Out-of-Matrix Decisions

These choices affect every row of the baseline matrix and must be made before running anything.

**Split strategy:**
- Random 80/10/10 — fast prototyping only; high variance on small datasets.
- 10-fold stratified CV — gold standard for TU datasets; use for all reported results.
- Canonical OGB split — mandatory when using OGB datasets; do not override.
- Scaffold split — for molecular datasets where chemical scaffold diversity matters.
- Time-based split — for temporal graphs; never use random split (look-ahead bias).

**Evaluation metric:**
- Accuracy — only for balanced datasets. Check `majority_class_ratio` first.
- F1-macro — imbalanced multi-class (ENZYMES: 6 classes with unequal support).
- AUC-ROC — imbalanced binary (ogbg-molhiv).
- MAE / RMSE — regression tasks. Report both; RMSE penalizes outliers harder.

**Graph type:**
- Static homogeneous — this codebase covers this directly.
- Temporal / dynamic — requires different convolutions (TGCN, EvolveGCN).
- Heterogeneous — requires `HeteroConv`, `HGT`, or `HAN`; baseline matrix changes (use metapath2vec as structure-only baseline).
- Signed — edges have +/− polarity; standard GNNs ignore sign.

---

## Section 3: Diagnostic Checklist

Before interpreting any GNN result, run through this checklist:

1. **Compute graph-level stats.** Number of graphs, avg/max node count, avg/max edge count, degree distribution, label balance. Reveals if the dataset is too small for deep learning or if the task is trivial.

2. **Run majority-class baseline.** If your GNN achieves ≈ majority_class_ratio with std < 1%, it has collapsed (see PITFALLS.md #1). Stop and diagnose before continuing.

3. **Run features-only baseline** (`uv run main.py baseline --method feature-mlp --dataset NAME`). If features-only matches the GNN, structure is not contributing.

4. **Run structure-only baseline** (`uv run main.py wl --datasets NAME`). If WL-SVM matches the GNN, the expressiveness advantage of the GNN is not being exploited. Consider whether the dataset actually requires structural learning.

5. **Run features + structure non-DL baseline** (`uv run main.py baseline --method graph-stats-rf --dataset NAME`). If this matches the GNN, additional complexity is not justified.

6. **Only then consider GNN.** If none of the above baseline columns are within 2pp of your GNN, the GNN is providing genuine value.

---

## Section 4: Model Selection Order

Start simple. Based on this repository's findings across 5 datasets:

1. **GraphSAGE** — most robust model across all datasets. Low variance, rarely collapses, trains reliably with default hyperparameters. Start here.
2. **GCN** — slightly less robust than SAGE (susceptible to degree-normalization issues on dense graphs), but faster and well-understood. Use as second choice.
3. **GIN** — highest theoretical expressiveness. Use when GCN/SAGE underperform and you have reason to believe the task requires higher expressiveness. Requires careful LR tuning (see PITFALLS.md #3).
4. **GAT** — use when attention interpretability is required (via `explain` subcommand), or when edge importance is expected to be heterogeneous. Run `--model gat_paper` for paper-faithful configuration on larger datasets.
5. **GINE** — use when edge features are available and you want to use them directly. Only available for datasets with `edge_attr` (e.g. MUTAG with bond types).

---

## Section 5: When to Stop Adding Complexity

Stop when:
- The "features + structure (non-DL)" baseline is within **2pp** of the best GNN mean accuracy. The GNN is not learning anything that a random forest on graph statistics can't capture.
- Switching from GCN to GIN does not improve accuracy. The extra expressiveness isn't needed for this dataset's discriminative signal.
- Accuracy variance is high (std > 10pp) and doesn't decrease with more regularization or hyperparameter tuning. The dataset is likely too small for reliable GNN training — consider data augmentation or switching to classical methods.
- The WL-SVM already matches or beats the best GNN (as on PROTEINS in this benchmark). Structure + features without deep learning is sufficient.
