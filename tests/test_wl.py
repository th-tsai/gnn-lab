from gnn_lab.dataset import load_dataset
from gnn_lab.wl_kernel import wl_feature_vectors


def test_wl_label_diversity_increases_with_h():
    dataset = load_dataset("MUTAG")
    X1 = wl_feature_vectors(dataset, h=1)
    X5 = wl_feature_vectors(dataset, h=5)
    assert X5.shape[1] >= X1.shape[1]
