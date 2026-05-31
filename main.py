"""Entry point

Commands:
  train-graph-cls   Run all models + baselines on all classification datasets (config/train-graph-cls.yaml)
  train-graph-reg   Run all models + baselines on all regression datasets    (config/train-graph-reg.yaml)
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "train-graph-cls": "gnn_lab.graph_cls",
    "train-graph-reg": "gnn_lab.graph_reg",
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
