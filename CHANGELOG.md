# Changelog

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
