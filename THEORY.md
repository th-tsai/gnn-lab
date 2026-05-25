# Theoretical Background

This document connects each architecture in the codebase to the underlying theory.
It is written to be read alongside the papers, not instead of them.

---

## 1. The Weisfeiler-Lehman (WL) Graph Isomorphism Test

The **1-WL test** (also called colour refinement) is a classical algorithm for
deciding whether two graphs are isomorphic:

1. Assign each node an initial colour based on its label (or degree).
2. Iteratively update each node's colour by hashing its own colour together with
   the **multiset** of its neighbours' colours.
3. After *h* rounds, two graphs are declared non-isomorphic if their colour
   histograms differ.

The WL test is **not complete** — there exist non-isomorphic graphs it cannot
distinguish (e.g. two regular graphs with the same degree sequence).

**In code:** `wl_kernel.py` implements exactly this procedure.  Each iteration
maps to one message-passing layer in a GNN.  Running `wl_kernel.py` gives you
the accuracy a perfect 1-WL classifier can achieve on a dataset — a theoretical
ceiling for any 1-WL-equivalent GNN.

---

## 2. GIN is maximally expressive (Xu et al., 2019)

**Key result (Theorem 3):** A GNN is at most as powerful as the 1-WL test in
distinguishing graph structures.  Furthermore, GINs *achieve* this upper bound.

The aggregation step in a GNN looks like:

$$h_v^{(k)} = \text{COMBINE}\!\left(h_v^{(k-1)},\; \text{AGGREGATE}\!\left(\{\!\{h_u^{(k-1)} : u \in \mathcal{N}(v)\}\!\}\right)\right)$$

For maximum expressiveness, both functions must be **injective** on multisets.
Xu et al. prove that the following is sufficient:

$$h_v^{(k)} = \text{MLP}\!\left((1 + \epsilon) \cdot h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\right)$$

- The **sum** aggregation (unlike mean or max) preserves multiset information
  exactly — it can distinguish {a, a, b} from {a, b, b}.
- The **MLP** (with sufficient width) is a universal approximator of any
  injective function on a finite domain.
- The learnable **ε** allows the model to weight the node's own embedding
  differently from its neighbours.

**In code:** `model.py:GIN` — `GINConv(_mlp(...), train_eps=True)` with
`global_add_pool`.  The JK-concatenation of per-layer readouts makes the final
representation sensitive to structure at every scale simultaneously.

**Practical implication:** If GIN does not beat `wl_kernel.py` on a dataset, the
dataset likely does not require expressiveness beyond 1-WL — or the GNN needs
more tuning.  Try `hparam_search.py` in that case.

---

## 3. Why GCN is less expressive

**Kipf & Welling (2017)** use the following normalised aggregation:

$$h_v^{(k)} = \sigma\!\left(\sum_{u \in \mathcal{N}(v) \cup \{v\}} \frac{1}{\sqrt{d_v \cdot d_u}}\, W h_u^{(k-1)}\right)$$

The degree normalisation `1/√(d_v · d_u)` makes the aggregation a **weighted
mean**, not a sum.  Weighted means cannot distinguish certain multisets (e.g. a
node with two neighbours {a, a} vs one neighbour {a}), so GCN is strictly weaker
than 1-WL.

Despite this, GCN often performs comparably to GIN on real datasets because:
- Real datasets rarely contain the adversarial graph pairs that expose
  expressiveness gaps.
- The normalisation acts as an implicit regulariser that can help on noisy data.

**In code:** `model.py:GCN` — `GCNConv` with `global_mean_pool`.

---

## 4. GraphSAGE: inductive, learnable aggregation

**Hamilton et al. (2017)** introduced GraphSAGE to handle inductive settings
(test nodes not seen during training).  The key idea: concatenate the node's own
embedding with an aggregated neighbourhood embedding, then apply a linear
transform:

$$h_v^{(k)} = W \cdot \text{CONCAT}\!\left(h_v^{(k-1)},\; \text{MEAN}\!\left(\{\!\{h_u^{(k-1)} : u \in \mathcal{N}(v)\}\!\}\right)\right)$$

Using MEAN aggregation also makes GraphSAGE weaker than 1-WL for the same
reason as GCN.  Other aggregators (max, LSTM) are possible but not implemented
here.

**In code:** `model.py:GraphSAGE` — `SAGEConv` uses the mean aggregator.

---

## 5. Graph Attention Networks (Veličković et al., 2018)

GAT replaces the fixed normalisation in GCN with **learned attention
coefficients**:

$$\alpha_{uv} = \text{softmax}_u\!\left(\text{LeakyReLU}\!\left(\mathbf{a}^\top [W h_v \,\|\, W h_u]\right)\right)$$

$$h_v^{(k)} = \sigma\!\left(\sum_{u \in \mathcal{N}(v) \cup \{v\}} \alpha_{uv} \cdot W h_u\right)$$

The self-loop `∪ {v}` is included because PyG's `GATConv` uses `add_self_loops=True`
by default, matching the original paper's formulation.

With *K* independent attention heads (multi-head attention), the output is
either concatenated (in hidden layers) or averaged (in the final layer).

Expressiveness-wise, GAT is still bounded by 1-WL — the attention weights are
smooth functions of the input, so they cannot implement an injective multiset
function in general.  However, the learned weights allow GAT to *focus* on
structurally important neighbours, which often matters more than expressiveness
on noisy real-world graphs.

**In code:** `model.py:GAT` — `GATConv` with `concat=False` (heads are
averaged), so the output dimension stays `hidden_channels` at every layer.
Use `explain.py` to visualise which edges receive high attention weight.

---

## 6. GINE: GIN with edge features (Hu et al., 2020)

Standard GIN ignores edge features.  **GINEConv** extends the aggregation:

$$h_v^{(k)} = \text{MLP}\!\left((1 + \epsilon) \cdot h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} \text{ReLU}(h_u^{(k-1)} + W_e \cdot e_{uv})\right)$$

The edge embedding `W_e · e_{uv}` is combined with the neighbour's node
embedding **inside** the activation: `ReLU(h_u^(k-1) + W_e · e_{uv})`.  This
means the edge features modulate which neighbour information passes through,
rather than being added after aggregation.  MUTAG has 4-dimensional one-hot
bond-type features (`edge_attr`) that GIN discards; GINE uses them.

**In code:** `model.py:GINE` — `GINEConv(_mlp(...), edge_dim=4)`.

---

## 7. Jumping Knowledge Networks (Xu et al., 2018)

Standard message passing uses only the *last* layer's node representation.
**Jumping Knowledge (JK)** aggregates representations from *all* layers:

| Mode | Formula | Notes |
| ---- | ------- | ----- |
| last | $h = h^{(K)}$ | Standard; only the deepest features. |
| cat  | $h = \text{CONCAT}(h^{(1)}, \ldots, h^{(K)})$ | Wider head; captures multi-scale info. |
| max  | $h = \text{MAX}(h^{(1)}, \ldots, h^{(K)})$ (element-wise) | Adaptive; head width unchanged. |

GIN always uses `cat` as in the original paper.  GCN/SAGE/GAT support all three
via `--jk`.  Try `--jk cat` on PROTEINS to see whether multi-scale
representations help.

---

## 8. Reading order

For a self-study path through the papers:

1. Weisfeiler & Lehman (1968) — original WL test (historical context)
2. Shervashidze et al. (2011) — [WL subtree kernel](https://jmlr.org/papers/v12/shervashidze11a.html)
3. Kipf & Welling (2017) — [GCN](https://arxiv.org/abs/1609.02907)
4. Hamilton et al. (2017) — [GraphSAGE](https://arxiv.org/abs/1706.02216)
5. Veličković et al. (2018) — [GAT](https://arxiv.org/abs/1710.10903)
6. Xu et al. (2018) — [Jumping Knowledge](https://arxiv.org/abs/1806.03536)
7. Xu et al. (2019) — [GIN / How Powerful are GNNs?](https://arxiv.org/abs/1810.00826) ← **start here**
8. Hu et al. (2020) — [GINE / Strategies for Pre-training GNNs](https://arxiv.org/abs/1905.12265)
9. Morris et al. (2020) — [TUDataset](https://arxiv.org/abs/2007.08663)
