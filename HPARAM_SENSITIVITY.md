# Hyperparameter Sensitivity

This document records which hyperparameters matter most for each (dataset, model) combination, derived from Optuna importance analysis. Run hparam searches first; results go to `result/optuna/`.

## How to run

```bash
# GNN model search
uv run main.py hparam --dataset ENZYMES --model gin --n-trials 100 --folds 3

# Classical baseline searches
uv run main.py hparam --dataset MUTAG --model wl-svm --n-trials 50 --folds 3
uv run main.py hparam --dataset PROTEINS --model graph-stats-rf --n-trials 50 --folds 3
uv run main.py hparam --dataset MUTAG --model feature-mlp --n-trials 50 --folds 3
uv run main.py hparam --dataset MUTAG --model graph2vec --n-trials 50 --folds 3
```

Results are saved to `hparam_results_{dataset}_{model}.json` in the project root.

## How to load Optuna importance (once studies are saved to DB)

```python
import optuna
study = optuna.load_study(study_name="...", storage="sqlite:///result/optuna/study_{dataset}_{model}.db")
importance = optuna.importance.get_param_importances(study)
for param, score in importance.items():
    print(f"  {param}: {score:.3f}")
```

---

## GNN sensitivity findings

> TBD — run `uv run main.py hparam` for each (dataset, model) and fill in below.

### MUTAG

| Model | Most important | 2nd | 3rd | Notes |
|-------|---------------|-----|-----|-------|
| GIN   | TBD | TBD | TBD | |
| GCN   | TBD | TBD | TBD | |
| SAGE  | TBD | TBD | TBD | |
| GAT   | TBD | TBD | TBD | Small n; expect dropout and lr to dominate |

### PROTEINS

| Model | Most important | 2nd | 3rd | Notes |
|-------|---------------|-----|-----|-------|
| GIN   | TBD | TBD | TBD | |
| GCN   | TBD | TBD | TBD | |
| SAGE  | TBD | TBD | TBD | |
| GAT   | TBD | TBD | TBD | |

### ENZYMES

| Model | Most important | 2nd | 3rd | Notes |
|-------|---------------|-----|-----|-------|
| GIN   | TBD | TBD | TBD | Expect lr to dominate (collapse issue) |
| GAT   | TBD | TBD | TBD | Expect lr to dominate |

### NCI1

| Model | Most important | 2nd | 3rd | Notes |
|-------|---------------|-----|-----|-------|
| GIN   | TBD | TBD | TBD | Expect lr to dominate |
| GAT   | TBD | TBD | TBD | Extreme lr sensitivity |

---

## Classical baseline sensitivity findings

> TBD — run classical hparam searches and fill in below.

### WL-SVM

**Parameters searched:** `h` (WL iterations), `C`, `kernel`, `gamma`

Expected findings:
- `h` is typically the most important: too few iterations miss substructure patterns; too many over-count on continuous-feature datasets (PROTEINS).
- `C` matters most after `h`.
- `kernel=rbf` generally beats `linear` on graph classification.

| Dataset | Best h | Best C | Best kernel | Notes |
|---------|--------|--------|-------------|-------|
| MUTAG   | TBD | TBD | TBD | |
| PROTEINS | TBD | TBD | TBD | h degrades with continuous features |
| IMDB-BINARY | TBD | TBD | TBD | |
| ENZYMES | TBD | TBD | TBD | |
| NCI1    | TBD | TBD | TBD | |

### Graph Statistics + RF

**Parameters searched:** `n_estimators`, `max_depth`, `min_samples_split`, `max_features`

Expected findings:
- `n_estimators=300–500` is often sufficient; returns diminish above that.
- `max_depth=None` (unlimited) often wins on small datasets; controlled depth helps on larger ones.
- `max_features` impact is dataset-specific.

| Dataset | Best n_est | Best depth | Notes |
|---------|------------|------------|-------|
| MUTAG   | TBD | TBD | |
| PROTEINS | TBD | TBD | |
| ENZYMES | TBD | TBD | |

### Feature-MLP

**Parameters searched:** `hidden`, `n_layers`, `lr`

Expected findings:
- `lr` dominates on most datasets.
- 1–2 layers sufficient for mean-pooled features (flattened graph-level vector).
- `hidden=128` is usually adequate.

### Graph2Vec

**Parameters searched:** `dimensions`, `wl_iterations`, `C`

Expected finding: `wl_iterations` and `C` dominate; `dimensions=128` is usually sufficient. On datasets with rich node features (MUTAG, NCI1), Graph2Vec will underperform WL-SVM regardless of tuning — the gap measures the cost of discarding continuous features.

---

## Caveats

- Rankings are dataset-specific. Do not generalise across datasets without re-running.
- Optuna importance analysis uses fANOVA by default; results can be noisy with fewer than 50 trials.
- For GNNs, `lr` sensitivity interacts with `num_layers` — a deeper network needs a smaller lr. Joint importance (interaction terms) is not captured by the per-parameter ranking.
