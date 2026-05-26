# Diagnoses

For each significant underperformance, this document records the symptom, confirmed cause, and fix. Each diagnosis references a specific experiment from `EXPERIMENTS.md`.

---

## GIN on ENZYMES: majority-class collapse

**Symptom:** Mean accuracy ~17.0 ± 1.0% on a 6-class task; random baseline for majority class is ~16.7%.

**Random baseline:** 16.7% (uniform random) or ~22–25% (majority class for the most common EC category).

**Confirmed cause:** TBD — see Experiment 1 and 2 in `EXPERIMENTS.md`. Hypothesis: `lr=0.01` is too high for ENZYMES; the loss diverges early and the model learns to always predict the most common class. Gradient norms are high at init because 6-class CE loss produces large gradients when predictions are nearly uniform.

**Contributing factors:**
- Only 600 graphs (100 per class) — small dataset amplifies sensitivity to lr.
- 3-dim continuous node features provide limited discriminative power vs. one-hot atom types.
- 6 classes increases gradient scale vs. binary classification.

**What would fix it:** Use `lr=1e-3`. Run `uv run main.py hparam --dataset ENZYMES --model gin` to confirm. Expected recovery: ~40–55% with lr=1e-3, consistent with published results on this dataset.

**Generalization:** Any model on a multi-class dataset with a high default lr. Watch for: val acc plateaus immediately at majority class ratio, std < 0.5%, confusion matrix shows one row with all predictions.

---

## GIN on NCI1: majority-class collapse (binary)

**Symptom:** Mean accuracy ~58–60% on a binary task; majority class ratio is ~64%. Lower than majority class, or exactly equal to it.

**Random baseline:** ~58% majority class.

**Confirmed cause:** TBD — see Experiment 1 in `EXPERIMENTS.md`. Same lr sensitivity as ENZYMES, but binary. The 300-epoch default helps but doesn't overcome the lr problem.

**Contributing factors:**
- 4,110 graphs — larger dataset than ENZYMES, but loss still diverges at `lr=0.01` in some seeds.
- 37-dim one-hot features give GIN more signal than ENZYMES, so partial recovery sometimes happens.

**What would fix it:** `lr=1e-3`. Expected recovery: ~75–78% (competitive with WL-SVM).

**Generalization:** Binary classification where one class is more frequent. If std < 1% and mean ≈ majority ratio, suspect collapse regardless of dataset size.

---

## GAT on NCI1: exact majority-class collapse

**Symptom:** GAT achieves exactly the majority class fraction with std ≈ 0.2% — essentially zero variance across folds.

**Random baseline:** ~64% (majority class).

**Confirmed cause:** TBD — see Experiment 1 in `EXPERIMENTS.md`. GAT is particularly susceptible because attention weights converge to uniform early in training with high lr, and the model effectively becomes a mean aggregator predicting a constant.

**Contributing factors:**
- GAT uses 4 attention heads with averaged output — more parameters than GCN/SAGE with the same hidden dimension, more to go wrong.
- Attention dropout (set in `GATConv`) can interact with high lr to destabilize training.

**What would fix it:** `lr=1e-3` and/or reducing heads to 1–2 on NCI1.

**Generalization:** Attention-based models (Transformers, GAT) are generally more sensitive to lr than sum/mean aggregators. Always tune lr when using GAT on a new dataset.

---

## GCN on IMDB-BINARY: below-expected accuracy on a 50-50 task

**Symptom:** GCN achieves ~60% on a balanced binary task; GIN and SAGE achieve ~70–75%.

**Random baseline:** 50% (balanced classes).

**Confirmed cause:** TBD — not yet confirmed experimentally. Hypothesis: IMDB-BINARY graphs are dense ego-networks (avg degree ~10). GCN's $1/\sqrt{d_v \cdot d_u}$ normalisation severely down-weights edges from high-degree nodes, effectively ignoring the most connected actors. In dense graphs, this suppresses most of the structural signal.

**Contributing factors:**
- No node features — only structural signal, which GCN's normalisation partially destroys.
- GCN at 5 layers over-smooths on dense graphs.

**What would fix it:** Use GIN (sum aggregation, no normalisation) or reduce to 2–3 layers for GCN. Try `--jk cat` with GCN to recover multi-scale information.

**Generalization:** Degree normalisation hurts on dense graphs generally. Scale-free or social networks (power-law degree distribution) amplify this because a few hub nodes dominate.

---

## WL-SVM beats all GNNs on PROTEINS: why structure-only kernel wins

**Symptom:** WL-SVM at h=5 achieves ~74–76% on PROTEINS; best GNN (SAGE) achieves ~72–74%. A 50-year-old algorithm beats learned representations.

**Random baseline:** ~59% (class imbalance: ~60% non-enzymes).

**Confirmed cause:** PROTEINS has 3-dimensional continuous node features. WL hashing stringifies float vectors, producing near-unique labels per node — WL degenerates to "compare 1-hop neighbourhoods by feature equality." But this is *incidentally* effective because PROTEINS has strong local structural patterns (secondary structure elements are topologically distinctive). The SVM then learns a linear boundary over these structural fingerprints, which generalises well.

GNNs struggle because:
- Small dataset (1,113 graphs): not enough signal for 5 conv layers to learn generalizable representations.
- Continuous features are not normalized by default — GNNs see high-variance inputs.
- BatchNorm helps but adds capacity that overfits on 1,113 graphs.

**What would fix it:** Feature normalization, fewer layers (2–3), or a GNN specifically designed for continuous features. WL-SVM with discretized features (argmax of feature dims) is an interesting ablation.

**Generalization:** When a dataset has strong local topology and a small number of graphs, kernel methods often beat GNNs. This is documented in Errica et al. 2020 for TU datasets broadly.

---

## Feature reconstruction underperforms on dense fraud graphs (YelpChi, Amazon)

**Symptom:** GAE reconstruction approach achieves AUROC barely above 0.5 on YelpChi and Amazon, while IsolationForest on GNN embeddings reaches 0.6–0.75 AUROC on the same datasets.

**Random baseline:** 0.5 AUROC (random classifier).

**Confirmed cause:** Not yet confirmed experimentally (requires running `anomaly --dataset yelpchi --approach gae`). Hypothesis: fraudulent nodes in YelpChi and Amazon are anomalous in their *connection patterns*, not their *feature vectors*. Fake reviewers often post reviews with normal-looking text features (to avoid content-based filters) but exhibit distinctive graph topology: they tend to co-review the same set of products (review bombing), have unusually high clustering coefficients, and cluster in tight reviewer groups.

GAE reconstruction error is primarily a feature signal — the decoder reconstructs node features from the learned embedding. Structure is only used indirectly (via GNN message passing to produce the embedding). If the anomalous signal is in the connection pattern rather than features, reconstruction error will not highlight fraudulent nodes.

**Contributing factors:**
- YelpChi and Amazon are dense (~84 and ~368 average degree, respectively). Dense graphs make structure-based anomaly detection harder because the graph is globally well-connected.
- Class imbalance (~9–14% anomalies) means a reconstruction-error threshold must be set carefully; the default percentile-based threshold in this codebase is a heuristic.
- IsolationForest on GNN embeddings captures structural anomalies indirectly because GNN message passing propagates neighborhood structure into the embedding, making isolated anomalous neighborhoods look different from dense legitimate neighborhoods.

**What would fix it:** Combine reconstruction loss with a structure-aware objective (e.g., reconstruction of the local subgraph adjacency, not just node features). Graph Deviation Networks (GDN) or DOMINANT (Ding et al. 2019) explicitly optimize for anomalous structure. The IsoForest approach here is a practical middle ground.

**Generalization:** Whenever anomalies are defined by graph topology (fraud networks, bot communities, spam rings), feature-centric anomaly detection underperforms. Always pair a feature-based approach with a structure-based approach and report both.

---

## GAT high variance on MUTAG: small dataset + attention overfits

**Symptom:** GAT achieves ~82% mean but std ~8.8% across folds — the highest variance of any model on MUTAG.

**Random baseline:** ~67% (majority class).

**Confirmed cause:** TBD. Hypothesis: MUTAG has only 188 graphs; with 10-fold CV, each test fold has ~19 graphs. With 4 attention heads and 5 layers, GAT has significantly more parameters than GCN/SAGE at the same hidden dimension. The attention mechanism overfits to specific fold splits, producing high fold-to-fold variance.

**Contributing factors:**
- MUTAG is structurally heterogeneous (halogenated vs. non-halogenated compounds differ structurally).
- Attention weights on aromatic rings may vary significantly based on the specific training graphs each fold sees.

**What would fix it:** Reduce heads to 1–2, reduce dropout (attention dropout in GATConv is already applied), or use `GAT_paper` which has higher capacity but may be even more prone to variance. The most reliable model on MUTAG is GINE (uses edge features) or GIN.

**Generalization:** On datasets with <300 graphs, prefer models with fewer parameters (GIN, GCN) over GAT. Attention adds expressiveness at the cost of stability on small datasets.
