# Design Decisions

Architecture, training, and methodology choices, with reasoning and revisit conditions.

---

## 2025-05: `num_layers = 5` default

**Context:** How deep should the default GNN be?

**Options considered:**
- A: 2–3 layers — matches node-cls papers (Kipf & Welling 2017 used 2 for Cora). Avoids over-smoothing. May under-reach in graph cls where distant nodes contribute to label.
- B: 5 layers — deeper representation, better capture of multi-hop structure in graph cls tasks.
- C: 8+ layers — diminishing returns, over-smoothing likely on small graphs.

**Choice:** 5 layers.

**Reasoning:** Graph classification tasks typically need to aggregate information from the entire graph. 5 layers gives a 5-hop receptive field, which is sufficient for the average diameter of MUTAG/PROTEINS (6–10 hops). GCN with 5 layers does risk over-smoothing, but BatchNorm mitigates this in practice for these small TU datasets.

**Revisit if:** Expanding to node classification — 5-layer GCN will likely over-smooth on CLUSTER/PATTERN. Use 2–3 layers for node cls tasks.

**Updated (Phase 8):** Confirmed — `node_cls.py` defaults to `num_layers=2`. 5 layers is kept as the `train` default for graph classification only.

---

## 2025-05: `hidden_channels = 64` default

**Context:** How wide should hidden layers be?

**Options considered:**
- A: 32 — fast, low parameter count.
- B: 64 — moderate, widely used in TU benchmarks.
- C: 128+ — high capacity, but risks overfitting on datasets with <200 graphs (MUTAG).

**Choice:** 64.

**Reasoning:** Matches common baselines in the literature (Errica et al. 2020 fair comparison). Wide enough to learn non-trivial representations; small enough not to overfit MUTAG.

**Revisit if:** Running on OGB datasets (much larger) — 128 or 256 may be appropriate.

---

## 2025-05: GIN uses sum pool; GCN/SAGE/GAT use mean pool

**Context:** Which readout pooling function?

**Options considered:**
- Sum — distinguishes graphs by total node count; theoretically required for GIN expressiveness (Xu et al. 2019).
- Mean — invariant to graph size; better for datasets with highly variable node counts.

**Choice:** Sum for GIN/GINE (theory-motivated); mean for GCN/SAGE/GAT (empirically more stable).

**Reasoning:** GIN's expressiveness proof assumes sum aggregation. GCN/SAGE lack the theoretical justification for sum, and mean proved empirically stabler across datasets of varying sizes (e.g. NCI1 has avg 30 nodes but ranges from 3–111).

**Revisit if:** Experimenting with graph regression where the target correlates with graph size — sum pooling would be more appropriate.

---

## 2025-05: GIN uses fixed JK-cat readout; GCN/SAGE/GAT use `jk="last"` by default

**Context:** Jumping Knowledge strategy.

**Options considered:**
- `"last"` — only the final layer's representation is used. Simple, consistent with original papers.
- `"cat"` — concatenate readouts from all layers. Wider head; more expressive; larger classifier.
- `"max"` — element-wise max before pooling. Compact; captures multi-scale features.

**Choice:** GIN always uses JK-cat (fixed); others default to `"last"` but support all three via `--jk`.

**Reasoning:** JK-cat for GIN follows Xu et al. 2019 §5, which shows layer-wise readout concatenation achieves maximum expressiveness. For GCN/SAGE/GAT, `"last"` is the default to match original papers; `--jk cat` is available when wider representation helps.

**Revisit if:** Node classification — JK is not meaningful for transductive node-level tasks (no pooling step).

**Updated (Phase 8):** Confirmed — node cls task uses `jk="last"` as effective default; JK-cat doesn't help when there's no pooling readout.

---

## 2025-05: `lr = 0.01` default (with collapse caveat)

**Context:** Learning rate for Adam optimizer.

**Options considered:**
- 1e-3 — standard Adam default. Conservative; avoids collapse.
- 1e-2 — 10x faster initial convergence; can diverge on harder datasets.
- Per-dataset tuning — most principled but requires hparam search upfront.

**Choice:** 0.01 default. Documented as a collapse risk on ENZYMES/NCI1 (see DIAGNOSES.md once Phase 3 is complete).

**Reasoning:** 0.01 converges faster on easy datasets (MUTAG, IMDB-BINARY) and matches many reported baselines. The collapse on ENZYMES/NCI1 is a known issue documented in Key Takeaway #3 — users are directed to `hparam` subcommand.

**Revisit if:** Defaults are changed based on Phase 3 LR sweep results.

---

## 2025-05: `ReduceLROnPlateau` chosen over `StepLR` / `CosineAnnealing`

**Context:** Learning rate scheduler.

**Options considered:**
- `StepLR` — predictable; easy to reason about; doesn't adapt to actual loss.
- `CosineAnnealing` — smooth decay; good theoretical properties; dataset-agnostic.
- `ReduceLROnPlateau` — adapts to actual val loss convergence; forgiving of variable dataset difficulty.

**Choice:** `ReduceLROnPlateau` with `factor=0.5, patience=20, min_lr=1e-5`.

**Reasoning:** The 5 datasets span very different convergence behaviors (MUTAG converges in 30 epochs; NCI1 needs 300). An adaptive scheduler reduces the need for per-dataset tuning. Scheduler ablation documented in Phase 3 experiments.

**Revisit if:** Phase 3 scheduler ablation shows StepLR matches Plateau performance on PROTEINS+GCN — if so, consider StepLR as a simpler default.

---

## 2025-05: 10-fold stratified CV

**Context:** Evaluation protocol.

**Options considered:**
- 80/10/10 random split — fast, single-run, high variance.
- 10-fold stratified CV — slower, gold standard for small datasets, low variance.

**Choice:** 10-fold stratified CV for benchmark; simple split available via `train` subcommand.

**Reasoning:** MUTAG has only 188 graphs — a single split can swing ±10pp. 10-fold stratified CV matches Errica et al. 2020 and allows fair comparison with literature.

**Revisit if:** Switching to large OGB datasets where 10-fold is prohibitively slow; use canonical OGB split instead (implemented via `--use-canonical-split`).

---

## 2025-05: `val_ratio = 0.1` of train

**Context:** How much of the training fold to use for validation?

**Options considered:**
- 0.1 (10%) — small enough to keep the training set large on small datasets.
- 0.2 (20%) — more reliable val estimate.

**Choice:** 0.1.

**Reasoning:** MUTAG has ~168 train+val graphs per fold at 10-fold. 10% val = ~17 val graphs — marginal but sufficient for early stopping. Reducing val set further risks noisy val accuracy.

**Revisit if:** Dataset has >10K graphs — 10% val would be wastefully large; 5% would suffice.

---

## 2025-05: `grad_clip = 1.0`

**Context:** Gradient clipping norm.

**Options considered:**
- 0 (disabled) — no clipping; risk of exploding gradients on ENZYMES/NCI1 with lr=0.01.
- 1.0 — common default; prevents gradient explosions without over-constraining learning.

**Choice:** 1.0 default, exposed as `--grad-clip`.

**Reasoning:** Empirically necessary for training stability on ENZYMES with default lr. Low overhead.

---

## 2025-05: `dropout = 0.5` in classifier head (GAT exempted post-Phase 1)

**Context:** Dropout rate in the two-layer MLP classifier.

**Options considered:**
- 0.0 — no regularization in head.
- 0.5 — standard; matches many graph classification baselines.

**Choice:** 0.5. GAT exempted — its GATConv layers already apply attention dropout at `dropout=self.dropout`.

**Reasoning:** 0.5 provides strong regularization for small datasets. For GAT, adding a second dropout in the head was empirically too aggressive (see PITFALLS.md #6) and contributed to high variance on MUTAG.

---

## 2025-05: BatchNorm in MLP for GIN/GINE

**Context:** Normalization in GINConv's internal MLP.

**Options considered:**
- No BN — simpler; works in node-cls GIN literature.
- BatchNorm — standard for graph cls; stabilizes training; documented in Xu et al. 2019 code.

**Choice:** BatchNorm after first linear in each MLP.

**Reasoning:** Empirically more stable on graph classification, where batch statistics are computed over a mix of node embeddings from many graphs. Without BN, GIN on ENZYMES diverges reliably.

---

## 2025-05: GAT uses `concat=False` for all layers (deviates from paper)

**Context:** Multi-head attention output: concatenate or average?

**Options considered:**
- A: `concat=True` for hidden layers, `concat=False` for final (paper-faithful) — higher capacity but variable hidden dim.
- B: `concat=False` throughout (simplified) — output dim stays `hidden_channels`; comparable to GCN/SAGE.

**Choice:** Simplified GAT (`concat=False` everywhere) as default. Paper-faithful `GAT_paper` added in Phase 5.

**Reasoning:** `concat=False` makes GAT directly comparable to GCN and GraphSAGE (same hidden_channels). Paper-faithful GAT has higher capacity and is available via `--model gat_paper` for comparison.

---

## 2025-05: Adopted `src/gnn_lab/` layout with subcommand dispatcher (Phase 0)

**Context:** Package organization.

**Options considered:**
- A: Scripts at root — simple; common in research repos; no install needed.
- B: `src/gnn_lab/` with subcommands — proper Python package; installable; dispatches cleanly.

**Choice:** `src/gnn_lab/` with CLI dispatcher.

**Reasoning:** The lab is expanding to node cls and regression (Phases 8–9). A proper package structure avoids import hell when tasks share `model.py`, `dataset.py`, `train.py`. The `src/` layout also prevents accidental imports from the project root.

---

## 2025-05: CI/linting runs locally via `ruff`; no `.github/workflows/`

**Context:** Continuous integration.

**Options considered:**
- A: GitHub Actions CI — automatic; enforces quality on every push; requires `.github/` in repo.
- B: Local `ruff` — manual; no overhead; researcher-friendly.

**Choice:** Local `ruff` only.

**Reasoning:** This is a research lab, not a production service. CI adds friction without benefit for a single-contributor repo. If a teammate is added, this decision should be revisited immediately.

**Revisit if:** More than one contributor, or the project is open-sourced.

---

## 2025-05: `output_level="edge"` for link prediction and edge regression

**Context:** How to produce per-edge scores from a node-embedding GNN?

**Options considered:**
- A: Add an explicit edge decoder module (MLP on concatenated endpoint embeddings).
- B: Return raw node embeddings (`output_level="edge"`) and compute dot product externally.

**Choice:** Dot product of raw node embeddings via `output_level="edge"`.

**Reasoning:** Dot product is the simplest inner-product edge scorer and is equivalent to the bilinear form used in classic matrix factorisation. Concatenation-MLP is more expressive but adds parameters that overfit on small/sparse graphs. Both link prediction (`link_pred.py`) and edge regression (`edge_reg.py`) use this design. The raw embedding returned by `output_level="edge"` is the JK-aggregated node representation before the MLP head — exactly the representation that encodes local neighbourhood structure.

**Revisit if:** A task requires asymmetric edge scoring (e.g. directed graphs) or richer pairwise interaction — upgrade to a 2-layer MLP decoder in that case.

---

## 2025-05: Hits@K + OGB hard negatives for link prediction evaluation

**Context:** What metric and negative sampling strategy to use for link prediction?

**Options considered:**
- AUC-ROC with random negatives — simple; inflated; not comparable to leaderboard.
- Hits@K with OGB canonical negatives — rigorous; directly comparable to published results.

**Choice:** Hits@K with OGB hard negatives for val/test; random negatives during training.

**Reasoning:** OGB provides pre-sampled hard negative edges that are not trivially distinguishable from true positives. Random negatives during training act as data augmentation (the model sees diverse non-edges) but do not compromise evaluation fairness. AUC-ROC with random negatives is documented as a pitfall (PITFALLS.md #10).

---

## 2025-05: GAE reconstruction + IsolationForest for anomaly detection

**Context:** Which approach for unsupervised graph anomaly detection?

**Options considered:**
- A: Graph Autoencoder (GAE) — reconstruct node features; anomaly score = reconstruction error.
- B: GNN + IsolationForest — use GNN embeddings as features; let IsoForest score anomalousness.
- C: One-class SVM or SVDD on GNN embeddings.

**Choice:** Implement both GAE and IsoForest; expose via `--approach gae|isoforest`.

**Reasoning:** GAE is fully unsupervised and gradient-based — it trains end-to-end but is primarily a feature signal. IsoForest on GNN embeddings is a practical middle ground: the GNN captures local structure, IsoForest handles the anomaly scoring without needing labels. Having both allows empirical comparison (documented in DIAGNOSES.md). SVDD is more principled but harder to tune without validation labels.

---

## 2025-05: scipy.sparse vectorized WL kernel

**Context:** WL feature extraction was too slow for PROTEINS (1,113 graphs × 5 iterations).

**Options considered:**
- A: Python double loop (per-node, per-neighbor) — simple; slow.
- B: scipy.sparse block-diagonal adjacency matrix — vectorized; 5–10× faster.

**Choice:** scipy.sparse approach.

**Reasoning:** A block-diagonal sparse adjacency across all graphs allows neighbour label aggregation as a single matrix multiply (`A.dot(one_hot)`). This is mathematically equivalent to the sorted-multiset WL representation (histogram of neighbour labels ≡ sorted multiset for graph classification purposes). Eliminates the Python-level loop over nodes and neighbours, giving a 5–10× speedup on PROTEINS. See `wl_kernel.py::wl_feature_vectors` docstring for the full equivalence proof.
