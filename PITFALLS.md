# GNN Training Pitfalls

Common failure modes with detection signatures, root causes, and fixes.

---

## 1. Majority-class collapse

**Symptom:** Model accuracy ≈ majority class ratio, with near-zero variance.

**Detection signature:** `std < 0.5%` AND `mean ≈ majority_class_ratio` (e.g. ENZYMES: 16.7 ± 0.0%, NCI1: 50.0 ± 0.2%).

**Cause:** Gradient signal is overwhelmed before the model learns any discriminative features. The easiest "solution" for the optimizer is to predict the most common class always. Common triggers: LR too high (loss diverges then settles at cross-entropy of all-same-class), class imbalance, architecture too deep for the dataset.

**Fix:** Reduce LR (1e-3 instead of 1e-2). Check loss curve — if loss drops to `log(1/num_classes)` in first few epochs and stays flat, the model collapsed. Run `uv run main.py hparam --dataset ENZYMES --model gin` to find a stable LR.

**First encountered:** Phase 1 analysis of v1 results; GIN on ENZYMES (17.0 ± 1.0%), GAT on NCI1 (50.0 ± 0.2%).

---

## 2. Non-stratified val split

**Symptom:** Val accuracy varies wildly across folds (±15pp or more) with no correlation to test accuracy. Model selection is unreliable.

**Detection signature:** `max(val_acc_folds) - min(val_acc_folds) > 15pp` for a stable model on a balanced dataset.

**Cause:** `StratifiedKFold.split()` returns class-ordered indices — the first `n_val` indices are all from class 0. Slicing `train_idx[:n_val]` as the val set creates a single-class val set, making val acc meaningless.

**Fix:** Use `train_test_split(..., stratify=labels[train_idx])` for the val split. Fixed in Phase 1 (`dataset.py`).

**First encountered:** Phase 1 code review. Root cause: `StratifiedKFold` index ordering. See DECISIONS.md (val_ratio).

---

## 3. LR too high on harder datasets

**Symptom:** Loss diverges or stays flat in first 5–10 epochs. Collapse to majority class.

**Detection signature:** Training loss does not decrease below `log(num_classes)` within 10 epochs.

**Cause:** Default `lr=0.01` is aggressive for datasets with many classes (ENZYMES: 6 classes) or large class imbalance. The wide JK-cat head in GIN (5 layers × 64 dims = 320-dim input) amplifies gradient magnitude.

**Fix:** Lower LR to `1e-3` or `1e-4`. Run hparam search. For ENZYMES specifically, `lr=1e-3` with 200 epochs works reliably.

---

## 4. WL kernel on continuous features

**Symptom:** Increasing `h` (WL iterations) doesn't improve WL-SVM accuracy on PROTEINS. Performance may degrade.

**Detection signature:** Feature matrix column count barely increases with `h` for datasets with continuous node features.

**Cause:** WL hashing stringifies the raw feature vector. For truly continuous features (PROTEINS: 3-dim float features), each node has a near-unique initial label. WL refinement cannot compress structure because the initial labels don't repeat. After 1 iteration, all nodes have unique hashes, and higher `h` just rehashes unique strings.

**Fix:** Discretize continuous features before WL (argmax for one-hot-like dims, binning for truly continuous). Documented in `wl_kernel.py::_initial_labels` docstring.

---

## 5. Test set peeking

**Symptom:** Test accuracy is tracked per epoch and implicitly used for model selection or early stopping tuning. Reported test accuracy is inflated.

**Detection signature:** Code contains `evaluate(model, test_loader, ...)` inside the training loop.

**Cause:** If you track `best_test_acc` alongside `best_val_acc`, any analysis or visualization of test acc per epoch creates tuning pressure — you're fitting hyperparameters to the test distribution.

**Fix:** Evaluate test set exactly once — after the epoch loop ends, using the best-val checkpoint. Fixed in Phase 1 (`main.py`, `benchmark.py`).

---

## 6. GAT dropout double-counting

**Symptom:** GAT underfits at `dropout=0.5`. High variance across runs. Worse than GCN on similar tasks.

**Detection signature:** GAT val acc significantly lower than GCN/SAGE with same hyperparameters.

**Cause:** `GATConv(dropout=dropout)` applies attention dropout inside the convolution. Adding a second `F.dropout(h, p=dropout)` in the MLP classifier head stacks two independent 50% dropouts, effectively applying ~75% dropout to activations between `lin1` and `lin2`.

**Fix:** Remove the `F.dropout` call from GAT's `forward` between `lin1` and `lin2`. Rely solely on GATConv's internal attention dropout. Fixed in Phase 1 (`model.py`).

---

## 7. AMP slowdown on small graphs

**Symptom:** Training is 10–20% slower with `--amp` than without.

**Detection signature:** Per-epoch wall clock increases when adding `--amp` flag.

**Cause:** Automatic Mixed Precision (AMP) is designed to speed up large matrix multiplications (matmul) by using FP16. For typical TU datasets with avg 20–40 nodes per graph, individual matrix operations are tiny. The FP16 type-conversion overhead and scaler step exceed savings.

**Fix:** Use `--amp` only on graphs with >100 nodes. For TU datasets (MUTAG, PROTEINS, IMDB-BINARY, ENZYMES, NCI1), omit `--amp`. See CLI reference in README.

---

## 8. TUDataset graph isomorphism across train/test

**Symptom:** Accuracy is suspiciously high, or performance is inconsistent with published benchmarks.

**Detection signature:** Same accuracy regardless of architecture, or performance much better than WL-SVM.

**Cause:** Some TU datasets contain isomorphic or near-isomorphic graphs split across train and test sets. The model can achieve high accuracy by memorizing subgraph patterns that appear in both splits, rather than learning generalizable features. This is a known data quality issue with the TU benchmark collection (Errica et al. 2020).

**Fix:** Be skeptical of unusually high accuracy. Compare against WL-SVM as a sanity check. Use OGB datasets for more reliable evaluation.

---

## 9. `StratifiedKFold` returns class-ordered indices

**Symptom:** See Pitfall #2 (non-stratified val split). This is the root cause.

**Detection signature:** Any code that slices `train_idx[:n]` from a `StratifiedKFold` output to create a val set.

**Cause:** `StratifiedKFold.split()` returns indices sorted by class label within each fold's training set, not randomly. The first `n` indices will disproportionately represent class 0.

**Fix:** Always use `train_test_split(..., stratify=labels[train_idx])` to carve out the val set after StratifiedKFold splits. Never slice `[:n]` from kfold train indices.

---

## 10. Random negatives give inflated link prediction metrics

**Symptom:** Hits@K or AUC-ROC appears competitive, but performance collapses to near-random when evaluated against hard negatives.

**Detection signature:** A simple heuristic (Common Neighbours, Adamic-Adar) achieves Hits@K > 50% when tested against random negatives, but < 10% against OGB-style hard negatives on the same dataset.

**Cause:** Random negative edges are almost always "easy" negatives — node pairs that are not merely unconnected but are in entirely different graph components or are distant in embedding space. A model that embeds nearby nodes similarly will trivially separate these easy negatives from true positives. This inflates Hits@K without the model having learned anything useful.

**Fix:** Always evaluate with OGB-canonical hard negatives when they are available (ogbl-collab, ogbl-ddi include pre-sampled negatives in the split). For datasets without canonical negatives, use type-constrained or in-degree-proportional negative sampling, not uniform random. Never report results from random-negative evaluation as comparable to OGB leaderboard results.

**First encountered:** Phase 11 link prediction implementation. The code uses OGB negatives for val/test evaluation; training-time random negatives are acceptable (they act as data augmentation) but eval metrics must use hard negatives.
