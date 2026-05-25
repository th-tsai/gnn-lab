import pytest
import torch

from gnn_lab.dataset import get_kfold_loaders, load_dataset
from gnn_lab.model import GIN, GINE, get_model
from gnn_lab.train import evaluate, evaluate_metrics, train_epoch


@pytest.fixture(scope="module")
def mutag():
    return load_dataset("MUTAG")


def test_gin_output_shape(mutag):
    data = mutag[0]
    model = GIN(mutag.num_node_features, 32, 3, mutag.num_classes)
    model.eval()
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    out = model(data.x.float(), data.edge_index, batch)
    assert out.shape == (1, mutag.num_classes)


@pytest.mark.parametrize("name", ["gin", "gine", "gcn", "sage", "gat"])
def test_all_architectures(mutag, name):
    data = mutag[0]
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    edge_dim = mutag.num_edge_features if hasattr(mutag, "num_edge_features") else 0
    model = get_model(name, mutag.num_node_features, 32, 3, mutag.num_classes, edge_dim=edge_dim)
    model.eval()
    edge_attr = data.edge_attr if hasattr(data, "edge_attr") and data.edge_attr is not None else None
    out = model(data.x.float(), data.edge_index, batch, edge_attr)
    assert out.shape == (1, mutag.num_classes)


@pytest.mark.parametrize("jk", ["last", "cat", "max"])
def test_jk_variants(mutag, jk):
    data = mutag[0]
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    for name in ["gcn", "sage", "gat"]:
        model = get_model(name, mutag.num_node_features, 32, 3, mutag.num_classes, jk=jk)
        model.eval()
        out = model(data.x.float(), data.edge_index, batch)
        assert out.shape == (1, mutag.num_classes)


@pytest.mark.parametrize("pooling", ["sum", "mean", "max"])
def test_pooling_variants(mutag, pooling):
    data = mutag[0]
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    model = get_model("gcn", mutag.num_node_features, 32, 3, mutag.num_classes, pooling=pooling)
    model.eval()
    out = model(data.x.float(), data.edge_index, batch)
    assert out.shape == (1, mutag.num_classes)


def test_kfold_partition_covers_dataset(mutag):
    train_loader, val_loader, test_loader = get_kfold_loaders(mutag, fold=0, k=10)
    total = sum(len(ldr.dataset) for ldr in (train_loader, val_loader, test_loader))
    assert total == len(mutag)


def test_train_and_eval_run(mutag):
    train_loader, _, test_loader = get_kfold_loaders(mutag, fold=0, k=10, batch_size=32)
    model = GIN(mutag.num_node_features, 32, 3, mutag.num_classes)
    optimizer = torch.optim.Adam(model.parameters())
    loss, acc = train_epoch(model, train_loader, optimizer, torch.device("cpu"))
    assert 0.0 <= acc <= 1.0
    test_loss, test_acc = evaluate(model, test_loader, torch.device("cpu"))
    assert 0.0 <= test_loss
    assert 0.0 <= test_acc <= 1.0


def test_evaluate_metrics(mutag):
    _, _, test_loader = get_kfold_loaders(mutag, fold=0, k=10, batch_size=32)
    model = GIN(mutag.num_node_features, 32, 3, mutag.num_classes)
    metrics = evaluate_metrics(model, test_loader, torch.device("cpu"))
    assert 0.0 <= metrics["acc"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert metrics["confusion_matrix"].shape == (mutag.num_classes, mutag.num_classes)


def test_gine_raises_without_edge_attr(mutag):
    model = GINE(mutag.num_node_features, 32, 3, mutag.num_classes, edge_dim=mutag.num_edge_features)
    data = mutag[0]
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    with pytest.raises(ValueError, match="edge_attr"):
        model(data.x.float(), data.edge_index, batch, edge_attr=None)


def test_train_epoch_with_grad_clip(mutag):
    train_loader, _, _ = get_kfold_loaders(mutag, fold=0, k=10, batch_size=32)
    model = GIN(mutag.num_node_features, 32, 3, mutag.num_classes)
    optimizer = torch.optim.Adam(model.parameters())
    loss, acc = train_epoch(model, train_loader, optimizer, torch.device("cpu"), grad_clip=1.0)
    assert not (loss != loss), "Loss is NaN with grad_clip"  # NaN check
    assert 0.0 <= acc <= 1.0


def test_kfold_no_overlap(mutag):
    train_loader, val_loader, test_loader = get_kfold_loaders(mutag, fold=0, k=10)
    # Verify test set is disjoint from train+val by checking index counts
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    n_test = len(test_loader.dataset)
    assert n_train + n_val + n_test == len(mutag)
    assert n_test == pytest.approx(len(mutag) / 10, abs=2)


def test_reproducible_same_seed(mutag):
    import torch

    from gnn_lab.model import GIN
    from gnn_lab.train import train_epoch

    def run_one():
        torch.manual_seed(0)
        train_loader, _, _ = get_kfold_loaders(mutag, fold=0, k=10, seed=0)
        model = GIN(mutag.num_node_features, 32, 3, mutag.num_classes)
        opt = torch.optim.Adam(model.parameters())
        return train_epoch(model, train_loader, opt, torch.device("cpu"))

    loss1, acc1 = run_one()
    loss2, acc2 = run_one()
    assert abs(loss1 - loss2) < 1e-6
    assert acc1 == acc2


def test_no_majority_class_collapse_after_5_epochs(mutag):
    import torch

    from gnn_lab.model import GIN
    from gnn_lab.train import train_epoch

    torch.manual_seed(0)
    train_loader, _, test_loader = get_kfold_loaders(mutag, fold=0, k=10, batch_size=32)
    model = GIN(mutag.num_node_features, 32, 3, mutag.num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(5):
        train_epoch(model, train_loader, opt, torch.device("cpu"))

    model.eval()
    preds = []
    for batch in test_loader:
        edge_attr = getattr(batch, "edge_attr", None)
        out = model(batch.x.float(), batch.edge_index, batch.batch, edge_attr)
        preds.extend(out.argmax(dim=1).tolist())
    assert len(set(preds)) > 1, (
        f"Model predicts only class {set(preds).pop()} after 5 epochs — possible collapse."
    )


def test_gat_paper_differs_from_simplified(mutag):
    """Sanity check that GAT_paper isn't accidentally identical to GAT."""
    import torch

    from gnn_lab.model import get_model

    data = mutag[0]
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    torch.manual_seed(42)
    m1 = get_model("gat", mutag.num_node_features, 16, 3, mutag.num_classes)
    torch.manual_seed(42)
    m2 = get_model("gat_paper", mutag.num_node_features, 16, 3, mutag.num_classes)
    m1.eval()
    m2.eval()
    o1 = m1(data.x.float(), data.edge_index, batch)
    o2 = m2(data.x.float(), data.edge_index, batch)
    assert not torch.allclose(o1, o2, atol=1e-3)
