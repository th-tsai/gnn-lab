"""Backward-compat shim — graph classification training now lives in tasks/graph_cls.py."""
from .tasks.graph_cls import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
