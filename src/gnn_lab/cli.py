"""CLI dispatcher for gnn_lab subcommands.

Routes `uv run main.py <command> [args...]` to the appropriate
submodule's main() function. The subcommand keyword is popped from
sys.argv so each submodule's argparse sees only its own arguments.
"""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "train":          "gnn_lab.tasks.graph_cls",
    "train-node":     "gnn_lab.tasks.node_cls",
    "train-reg":      "gnn_lab.tasks.regression",
    "train-edge-reg": "gnn_lab.tasks.edge_reg",
    "train-link":     "gnn_lab.tasks.link_pred",
    "anomaly":        "gnn_lab.tasks.anomaly",
    "node-emb":       "gnn_lab.tasks.node_emb",
    "graph-emb":      "gnn_lab.tasks.graph_emb",
    "benchmark":      "gnn_lab.benchmark",
    "wl":             "gnn_lab.wl_kernel",
    "explain":        "gnn_lab.explain",
    "hparam":         "gnn_lab.hparam_search",
    "baseline":       "gnn_lab.baselines",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: uv run main.py <command> [args...]")
        print(f"Commands: {', '.join(COMMANDS)}")
        sys.exit(0 if len(sys.argv) >= 2 else 1)

    cmd = sys.argv.pop(1)
    if cmd not in COMMANDS:
        sys.exit(f"Unknown command: {cmd}. Choose from: {', '.join(COMMANDS)}")

    module = importlib.import_module(COMMANDS[cmd])
    module.main()


if __name__ == "__main__":
    main()
