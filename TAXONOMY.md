# Graph ML Task Taxonomy

This document covers graph ML tasks that are **intentionally not implemented** in
`gnn-lab`. For each task: what it is, which models handle it, which datasets to
use, and why this lab doesn't implement it.

Use this as a reference when a new task comes up. If the conditions in "Relevant
if" are met, promote the task to the main roadmap.

---

## Node Regression

**Definition:** Predict a continuous scalar value for each node in a graph.

**Canonical models:**
- GCN, SAGE, GAT (same architectures as node classification, output head
  changed to 1 scalar)
- SIGN (scalable GNN for large graphs via pre-computation)

**Canonical datasets:**
- QM9 atom-level (non-standard — QM9 is normally used as graph regression)
- METR-LA / PEMS-BAY: traffic speed/flow prediction at road sensors
  (temporal component makes these harder than pure node regression)
- MOLPCBA node-level properties (experimental)

**Evaluation metric:** MAE, RMSE per target

**Why not implemented here:** No canonical GNN benchmark for node regression
exists with agreed-upon splits. The closest datasets (traffic networks) have a
temporal component requiring sequence-aware architectures (ST-GCN, DCRNN) that
are out of scope. QM9 atom-level targets are non-standard and rarely cited.

**Relevant if:** A specific domain dataset with continuous node labels and static
graph structure becomes available (e.g., predicting per-atom energies in a
fixed molecular graph).

---

## Node Ranking

**Definition:** Predict a relevance rank ordering over nodes (learning-to-rank
at the node level). Output is a ranked list, not a class label or scalar.

**Canonical models:**
- GCN/SAGE with pairwise/listwise ranking loss (RankNet, ListNet adapted for
  node embeddings)
- Graph Attention Networks with learned importance scores

**Canonical datasets:**
- No widely-adopted GNN-specific ranking benchmark exists.
- Academic citation impact ranking (proprietary or domain-specific datasets)
- Web graph PageRank reproduction (synthetic)

**Evaluation metric:** NDCG, MRR, Kendall's τ

**Why not implemented here:** No canonical publicly available benchmark dataset.
Node ranking reduces to a loss-function change on top of any node classification
GNN — the architecture is identical; only the training objective changes. Not
worth separate infrastructure without a concrete dataset.

**Relevant if:** A specific use case demands ranked node outputs (e.g., ranking
suppliers by disruption risk in a supply chain graph, or ranking papers by
predicted citation count in a citation network).

---

## Edge Classification

**Definition:** Predict the **type** of an existing edge (multi-class). Distinct
from link prediction (which predicts whether an edge exists at all).

**Canonical models:**
- RGCN (Relational GCN, Schlichtkrull et al. 2018) — relation-aware message
  passing; different weight matrices per edge type
- CompGCN (Vashishth et al. 2020) — compositional relation-aware convolutions
- R-GAT — attention-based RGCN variant

**Canonical datasets:**
- FB15k-237: Freebase knowledge graph, 237 relation types, 15K entities
- WN18RR: WordNet, 11 relation types, 40K entities
- ogbl-biokg: OGB biological knowledge graph, 51 relation types

**Evaluation metric:** MRR, Hits@1/3/10 (knowledge graph completion metrics)

**Why not implemented here:** Requires relation-aware GNN architectures (RGCN,
CompGCN) that are fundamentally different from the homogeneous GNNs in this
repo. The training objective (link-level multi-class) and dataset format
(head, relation, tail triples) require a separate codebase design. The
edge-regression task in Phase 10 uses a simpler scalar edge target on a
homogeneous graph — a different problem.

**Relevant if:** A knowledge graph use case arises (e.g., predicting
product→component→supplier relation types in a supply chain ontology).
Promote to implementation when a KG-specific dataset is available.

---

## Temporal Graph Learning

**Definition:** Graphs where nodes and/or edges appear, disappear, or change
attributes over time. Two sub-variants:

- **Continuous-time:** Events happen at arbitrary timestamps. Models: TGAT
  (Xu et al., 2020), TGN (Rossi et al., 2020 — uses a memory module per node).
- **Discrete-time:** A sequence of graph snapshots at fixed intervals. Models:
  EvolveGCN (Pareja et al., 2020), ROLAND (You et al., 2022).

**Canonical models:**
- TGAT: Temporal Graph Attention Network (continuous-time events as sequences)
- TGN: Temporal Graph Networks (memory module + message aggregation)
- EvolveGCN: GRU/LSTM-based evolution of GCN weights across snapshots

**Canonical datasets:**
- JODIE: Wikipedia edit events, Reddit post interactions (continuous-time)
- METR-LA: traffic sensor readings (discrete-time, regression)
- ogbl-collab with year attribute: co-authorship evolving over years
- Temporal SBM (synthetic benchmarks for TGAT/TGN papers)

**Evaluation metric:** For temporal link prediction: MRR, Hits@K.
For temporal node regression: MAE, RMSE.

**Why not implemented here:** Requires fundamentally different model
architectures (memory modules, temporal attention over event sequences) and
training pipelines (chronological splitting, no data leakage from future).
The Elliptic Bitcoin dataset in Phase 12 has 49 time steps, but is used here
as a static snapshot — temporal modelling would require per-timestep training.

**Relevant if:** A time-series graph task arises (e.g., supply chain disruption
prediction where supplier relationships evolve monthly, or fraud detection on
transaction streams with temporal patterns).

---

## Knowledge Graph Completion

**Definition:** Given a knowledge graph of (head_entity, relation, tail_entity)
triples, predict missing triples. A special case of edge classification where
the goal is to complete the graph, not just classify known edges.

**Canonical models:**
- TransE (Bordes et al., 2013): h + r ≈ t in embedding space
- DistMult (Yang et al., 2015): bilinear scoring h · r · t
- RotatE (Sun et al., 2019): relation as rotation in complex space
- RGCN encoder + DistMult decoder (end-to-end GNN approach)
- CompGCN (most expressive GNN-based KG completion model)

**Canonical datasets:**
- FB15k-237: Freebase (15k entities, 237 relations)
- WN18RR: WordNet (40k entities, 11 relations)
- ogbl-biokg: Biological entities across 5 types, 51 relations

**Evaluation metric:** MRR, Hits@1, Hits@3, Hits@10

**Why not implemented here:** KG completion has its own ecosystem of models
(translation-based, bilinear, rotation-based) that differ from the homogeneous
message-passing GNNs in this codebase. The dataset format (entity–relation–entity
triples) and negative sampling strategies (type-constrained negatives) differ
significantly from TU/OGB datasets. Maintaining two parallel GNN ecosystems in
one codebase is not justified without a concrete downstream use case.

**Relevant if:** A supply chain ontology use case emerges (product → component →
supplier relationships modelled as a typed knowledge graph, with the goal of
predicting missing supplier-product relationships). Promote to a separate
`kgc/` module when a concrete dataset is available.

---

## Graph Clustering / Community Detection (Unsupervised)

**Definition:** Partition graph nodes into clusters without labels. Output is a
cluster assignment per node.

**Canonical models:**
- DiffPool (Ying et al., 2018): differentiable pooling with soft cluster assignments
- MinCutPool (Bianchi et al., 2020): spectral clustering objective as loss
- DMoN (Tsitsulin et al., 2023): degree-corrected modularity objective

**Canonical datasets:**
- Stochastic Block Model (SBM) synthetic graphs (CLUSTER from Dwivedi et al.
  is the supervised variant)
- CORA/AMZN as pseudo-ground-truth for community structure
- No universally agreed benchmark — evaluation metric choice changes rankings

**Evaluation metric:** NMI (Normalized Mutual Information), Conductance, Modularity

**Why not implemented here:** Unsupervised evaluation is inherently ambiguous —
NMI requires ground-truth labels (contradicting "unsupervised"), conductance
and modularity are not correlated with classification accuracy. The CLUSTER
dataset in Phase 8 is the *supervised* version of this task and is implemented.
The unsupervised variant lacks standard benchmarks with agreed-upon metrics.

**Relevant if:** An application requires automatic discovery of clusters in a
graph without any labels (e.g., discovering functional modules in a protein
interaction network, or identifying supply chain tiers without pre-defined
categories).

---

## Graph Generation

**Definition:** Generate new graphs with desired properties (novelty, validity,
diversity, property targets). Applications: drug discovery, materials design,
circuit layout.

**Canonical models:**
- GraphVAE (Simonovsky & Komodakis, 2018): VAE on graph adjacency
- JTVAE (Jin et al., 2018): junction tree VAE for molecules
- GraphAF (Shi et al., 2020): auto-regressive flow-based generation
- DiGress (Vignac et al., 2023): diffusion-based graph generation (SOTA)
- MolDiff, GDSS: score-based diffusion for molecules

**Canonical datasets:**
- ZINC-250K: molecule generation benchmark
- QM9: generation with property optimization
- GuacaMol benchmark suite: multi-objective molecular generation
- MOSES: standardized molecular generation metrics

**Evaluation metric:**
- Validity: fraction of generated graphs that are chemically valid
- Uniqueness: fraction of unique generated graphs
- Novelty: fraction not in training set
- FCD (Fréchet ChemNet Distance): distribution similarity
- NSPDK MMD: graph kernel-based distribution distance

**Why not implemented here:** Graph generation requires fundamentally different
architectures (VAEs, flows, diffusion models) and a significantly more complex
training/evaluation pipeline than discriminative tasks. Evaluation is
multi-dimensional (validity, uniqueness, novelty, property scores) and
non-trivial to implement correctly. Training cost is high even for small
molecular datasets. Most relevant for drug discovery; promote to a separate
module only if generative molecular design is a concrete goal.

**Relevant if:** Novel molecule generation or materials design is required
(e.g., generating candidate molecules with high predicted binding affinity,
or designing new alloy compositions with target mechanical properties).
