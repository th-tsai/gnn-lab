# Experiments

Each experiment tests a specific claim or diagnoses a failure mode. All experiments are run with `uv run main.py benchmark` or `uv run main.py hparam` unless noted.

Results are saved to `result/experiments/`. Run the benchmark commands to populate the JSON files; this document records the hypotheses and conclusions once data is available.

---

## Experiment 1: LR sweep on collapse cases

**Hypothesis:** GIN on ENZYMES and GAT on NCI1 collapse to the majority class at the default `lr=0.01`. Reducing lr to `1e-3` or `1e-4` should recover meaningful accuracy.

**Setup:** models = [gin, gat], datasets = [ENZYMES, NCI1], lrs = [1e-2, 1e-3, 1e-4], fixed params = default (hidden=64, layers=5, dropout=0.5, epochs=200/300), seed=42, k=10.

**Command:**
```bash
# Run manually via Python or extend benchmark.py with --lr flag:
uv run main.py benchmark --datasets ENZYMES NCI1 --models gin gat \
    --out result/experiments/lr_sweep.json
# Repeat with different --lr values and merge results
```

**Result:** `result/experiments/lr_sweep.json` — TBD (run the command above)

**Plot:** `result/experiments/lr_sweep.png` — 4 subplots (ENZYMES×GIN, ENZYMES×GAT, NCI1×GIN, NCI1×GAT), x=lr (log scale), y=test acc with error bars.

**Conclusion:** TBD — expected: collapse at 1e-2, recovery at 1e-3. See `DIAGNOSES.md` for full diagnosis.

**Action taken:** TBD — expected: update README Key Takeaway on collapse to cite this experiment.

---

## Experiment 2: Per-class metrics on collapsed runs

**Hypothesis:** Collapsed runs (std < 0.5%, mean ≈ majority class ratio) predict only the majority class. Per-class recall should show one class at ~1.0 and all others at ~0.0.

**Setup:** For each (model, dataset, lr) from Experiment 1 where collapse is confirmed, run `evaluate_metrics` to get per-class precision and recall.

**Command:**
```bash
uv run main.py train --dataset ENZYMES --model gin --lr 0.01 \
    --save-dir checkpoints/  # inspect confusion matrix in output
```

**Result:** `result/experiments/collapse_perclass.json` — TBD

**Conclusion:** TBD — expected: confirms that "accuracy" in collapsed runs equals the majority class frequency, not a meaningful classification signal.

**Action taken:** TBD — expected: update DIAGNOSES.md with confirmed collapse signatures.

---

## Experiment 3: Scheduler ablation (ReduceLROnPlateau vs StepLR)

**Hypothesis:** ReduceLROnPlateau adapts to dataset difficulty, giving better convergence than StepLR on harder datasets (ENZYMES, NCI1) while being comparable on easier ones.

**Setup:** model=GCN, dataset=PROTEINS, k=10, epochs=100, all other params default. Compare `--scheduler plateau` vs `--scheduler steplr`.

**Command:**
```bash
uv run main.py benchmark --datasets PROTEINS --models gcn --scheduler plateau \
    --out result/experiments/scheduler_plateau.json
uv run main.py benchmark --datasets PROTEINS --models gcn --scheduler steplr \
    --out result/experiments/scheduler_steplr.json
```

**Result:** `result/experiments/scheduler_ablation.json` — TBD

**Conclusion:** TBD — expected: plateau ≥ steplr on PROTEINS; larger gap on ENZYMES where plateau can react to slow convergence.

**Action taken:** TBD — expected: cite as justification for ReduceLROnPlateau default in DECISIONS.md.

---

## Experiment 4: GIN without BatchNorm ablation

**Hypothesis:** Removing BatchNorm from GIN's MLP increases variance and reduces mean accuracy, particularly on small or class-imbalanced datasets.

**Setup:** model=GIN, dataset=ENZYMES, lr=1e-3 (post-fix, to avoid confounding with collapse), k=10, epochs=200. Compare `--no-bn` vs default (with BN).

**Command:**
```bash
uv run main.py benchmark --datasets ENZYMES --models gin \
    --out result/experiments/gin_bn_ablation_with_bn.json
# Then run with --no-bn flag (requires passing through to benchmark; use train command per fold)
uv run main.py train --dataset ENZYMES --model gin --lr 1e-3 --no-bn --epochs 200
```

**Result:** `result/experiments/gin_bn_ablation.json` — TBD

**Conclusion:** TBD — expected: BatchNorm reduces variance significantly; removing it destabilizes training on the 6-class ENZYMES task.

**Action taken:** TBD — expected: cite in DECISIONS.md entry for BatchNorm in MLP.
