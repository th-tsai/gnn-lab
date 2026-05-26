# Changelog

## v0.3 (multi-task expansion — Phases 5–14)

### New task types
- **Link prediction** (`train-link`): GNN dot-product scorer on ogbl-collab and ogbl-ddi; Hits@K + MRR metrics; OGB hard negatives for evaluation.
- **Graph anomaly detection** (`anomaly`): GAE reconstruction approach and GNN + IsolationForest approach; AUROC + AP metrics; Elliptic, YelpChi, Amazon datasets.
- **Node embeddings** (`node-emb`): Node2Vec training + LogReg evaluation + t-SNE visualization; Cora, CiteSeer, PubMed.
- **Graph embeddings** (`graph-emb`): Graph2Vec training + SVC k-fold + t-SNE visualization; all 5 TU datasets.

### New baselines
- Node classification: `node2vec-lr` (Node2Vec + LogReg), `correct-and-smooth` (MLP + C&S post-processing)
- Graph regression: `reg-graph-stats-rf` (graph stats + RF), `reg-morgan-fp-rf` (Morgan fingerprints + RF)
- Link prediction: `link-cn` (Common Neighbours), `link-aa` (Adamic-Adar), `link-ra` (Resource Allocation), `link-node2vec` (Node2Vec dot)
- Anomaly detection: `anomaly-isoforest` (IsolationForest), `anomaly-lof` (Local Outlier Factor)

### Performance improvements
- WL kernel vectorized via scipy.sparse block-diagonal adjacency: 5–10× speedup on PROTEINS; mathematically equivalent to sorted-multiset WL.

### Documentation
- README: per-dataset introductions for all 7 task families; results placeholder tables for all tasks; updated CLI reference; expanded baseline matrix.
- PITFALLS.md: added #10 (random negatives inflate link prediction metrics).
- DIAGNOSES.md: added feature-reconstruction-underperforms-on-dense-fraud-graphs entry.
- DECISIONS.md: added entries for `output_level="edge"`, Hits@K evaluation, GAE+IsoForest design, WL vectorization.
- PLAYBOOK.md: baseline matrix updated with file references for all implemented methods.
- TAXONOMY.md: documents 7 intentionally unimplemented tasks.
- 18 EDA notebooks added (graph cls, node cls, graph reg, edge reg, link pred, anomaly detection).

### Other
- `GAT_paper` model added (paper-faithful concat heads in hidden layers).
- `hparam_search.py` extended with wl-svm, graph-stats-rf, feature-mlp, graph2vec branches.
- `--compile`, fused Adam, `num_workers`, `pin_memory`, `wall_clock_s`, `peak_gpu_mb` benchmark flags (Phase 7).

---

## v2 (post bug-fix benchmark)

Code changes since v1:
- Stratified val split (`dataset.py`)
- Test set evaluated once per fold, not every epoch (`main.py`, `benchmark.py`)
- `cudnn.deterministic` set in benchmark (`benchmark.py`)
- GAT head dropout removed (`model.py`)
- WL initial-label docstring (no behavior change)

Delta table (acc_v2 - acc_v1, percentage points):

| Dataset     | GIN | GINE | GCN | SAGE | GAT |
| ----------- | --- | ---- | --- | ---- | --- |
| MUTAG       | TBD | TBD  | TBD | TBD  | TBD |
| PROTEINS    | TBD | —    | TBD | TBD  | TBD |
| IMDB-BINARY | TBD | —    | TBD | TBD  | TBD |
| ENZYMES     | TBD | —    | TBD | TBD  | TBD |
| NCI1        | TBD | —    | TBD | TBD  | TBD |

Largest movers and likely cause: <fill after rerun>
