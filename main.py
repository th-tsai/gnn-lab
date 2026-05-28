"""Entry point

Commands:
  train-cls   GNN graph classification  (MUTAG, PROTEINS, ...)
  train-reg   GNN graph regression      (ZINC, QM9)
  baseline    Classical ML baselines    (WL-SVM/SVR, RF)
"""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "train-cls": "gnn_lab.graph_cls",
    "train-reg": "gnn_lab.graph_reg",
    "baseline":  "gnn_lab.baselines",
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) >= 2 else 1)

    cmd = sys.argv.pop(1)
    if cmd not in COMMANDS:
        sys.exit(f"Unknown command: {cmd!r}. Choose from: {', '.join(COMMANDS)}")

    module = importlib.import_module(COMMANDS[cmd])
    module.main()
