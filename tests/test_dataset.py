import numpy as np
import pytest

from gnn_lab.dataset import get_kfold_loaders, load_dataset


@pytest.fixture(scope="module")
def mutag():
    return load_dataset("MUTAG")


def test_val_split_is_stratified(mutag):
    """After Phase 1 fix, val class distribution should match the dataset's
    overall class distribution within 10pp across all folds. Pre-fix code
    produced ranges of 15+pp."""
    labels = np.array([int(d.y) for d in mutag])
    overall_ratio = labels.mean()
    for fold in range(10):
        _, val_loader, _ = get_kfold_loaders(mutag, fold=fold, k=10, val_ratio=0.1)
        val_labels = np.concatenate([batch.y.numpy() for batch in val_loader])
        diff = abs(val_labels.mean() - overall_ratio)
        assert diff < 0.10, (
            f"Fold {fold}: val ratio {val_labels.mean():.3f} differs from "
            f"overall {overall_ratio:.3f} by {diff:.3f} (>10pp)."
        )
