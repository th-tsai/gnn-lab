"""Classical ML baselines.

Available baselines:
  Classification: wl-svm, ecfp-rf
  Regression:     ecfp-rf

`ecfp-rf` builds Morgan fingerprints from either:
  - `data.smiles` (MoleculeNet datasets like ESOL), or
  - reconstructed RDKit Mol from ZINC's atom_type / bond_type codes.
Auto-skips on datasets where neither path produces a parseable molecule
(e.g., PROTEINS, MUTAG via TUDataset).
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


class BaselineNotApplicable(Exception):
    """Baseline can't run on this dataset (e.g., ECFP needs SMILES)."""


def _wl_features(dataset, h: int = 5) -> np.ndarray:
    """WL subtree kernel features (one row per graph)."""
    adjs, graph_labels = [], []
    for data in dataset:
        ei = data.edge_index
        adj: dict[int, list[int]] = defaultdict(list)
        for s, t in zip(ei[0].tolist(), ei[1].tolist()):
            adj[s].append(t)
        if data.x is not None and data.num_node_features > 0:
            labels = data.x.argmax(dim=1).tolist()
        else:
            deg: dict[int, int] = defaultdict(int)
            for s in ei[0].tolist():
                deg[s] += 1
            labels = [deg[v] for v in range(data.num_nodes)]
        adjs.append(adj)
        graph_labels.append(labels)

    label_map: dict = {}
    uid = 0

    def get_id(key: object) -> int:
        nonlocal uid
        if key not in label_map:
            label_map[key] = uid
            uid += 1
        return label_map[key]

    counters: list[Counter] = [Counter() for _ in dataset]
    for iteration in range(h + 1):
        for i, labels in enumerate(graph_labels):
            for lbl in labels:
                counters[i][get_id((iteration, lbl))] += 1
        if iteration < h:
            graph_labels = [
                [
                    get_id(
                        (
                            (iteration, labels[v]),
                            tuple(sorted(labels[u] for u in adj[v])),
                        )
                    )
                    for v in range(len(labels))
                ]
                for labels, adj in zip(graph_labels, adjs)
            ]

    X = np.zeros((len(dataset), uid))
    for i, c in enumerate(counters):
        for k, v in c.items():
            X[i, k] = v
    return X


# Atom-type encoding used by ZINC (benchmarking-gnns convention).
_ZINC_ATOMS = [
    "C", "O", "N", "F", "C H1", "S", "Cl", "O -", "N H1 +", "Br",
    "N H3 +", "N H2 +", "N +", "N -", "S -", "I", "P", "O H1 +", "N H1 -", "O +",
    "S +", "P H1", "P H2", "C H2 -", "P +", "S H1 +", "C H1 -", "P H1 +",
]


def _parse_zinc_atom(spec: str):
    """Parse a ZINC atom-type spec like 'C', 'N H1 +', or 'O -' into an RDKit Atom."""
    from rdkit.Chem import Atom

    parts = spec.split()
    atom = Atom(parts[0])
    charge, n_h, has_h = 0, 0, False
    for tok in parts[1:]:
        if tok == "+":
            charge = 1
        elif tok == "-":
            charge = -1
        elif tok.startswith("H"):
            has_h = True
            n_h = int(tok[1:]) if len(tok) > 1 else 1
    atom.SetFormalCharge(charge)
    if has_h:
        atom.SetNumExplicitHs(n_h)
        atom.SetNoImplicit(True)
    return atom


def _zinc_data_to_mol(data):
    """Reconstruct an RDKit Mol from ZINC's atom_type / bond_type integer codes.

    Returns None if the graph isn't ZINC-encoded or RDKit rejects it.
    """
    if data.x is None or getattr(data, "edge_attr", None) is None:
        return None
    # ZINC atom codes are integer; one-hot or continuous features aren't.
    if data.x.dtype.is_floating_point:
        return None

    codes = [int(c) for c in data.x.view(-1).tolist()]
    if not all(0 <= c < len(_ZINC_ATOMS) for c in codes):
        return None

    from rdkit import Chem
    from rdkit.Chem import BondType, RWMol

    bond_map = {1: BondType.SINGLE, 2: BondType.DOUBLE, 3: BondType.TRIPLE, 4: BondType.AROMATIC}
    ea = data.edge_attr.view(-1)
    if not all(int(b) in bond_map for b in ea.tolist()):
        return None

    mol = RWMol()
    for c in codes:
        mol.AddAtom(_parse_zinc_atom(_ZINC_ATOMS[c]))

    ei = data.edge_index
    seen: set[tuple[int, int]] = set()
    for k in range(ei.shape[1]):
        # PyG edge_index is bidirectional — dedup by canonical (a, b) with a < b.
        i, j = int(ei[0, k]), int(ei[1, k])
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        mol.AddBond(a, b, bond_map[int(ea[k])])

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol.GetMol()


def _data_to_mol(data):
    """Get an RDKit Mol from a Data object — data.smiles if present, else ZINC reconstruction."""
    smi = getattr(data, "smiles", None)
    if smi is not None:
        from rdkit import Chem
        return Chem.MolFromSmiles(smi)
    return _zinc_data_to_mol(data)


def _ecfp_features(dataset, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Morgan/ECFP fingerprints from data.smiles or reconstructed ZINC Mol."""
    from rdkit.Chem import AllChem

    X = np.zeros((len(dataset), n_bits), dtype=np.float32)
    n_ok = 0
    for i, d in enumerate(dataset):
        mol = _data_to_mol(d)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        X[i] = np.array(fp, dtype=np.float32)
        n_ok += 1
    if n_ok == 0:
        raise BaselineNotApplicable(
            "ECFP needs data.smiles (MoleculeNet) or ZINC-encoded atom_type/bond_type"
        )
    return X


def run_cls_baseline(
    method: str, dataset, folds: int = 10, wl_h: int = 5, seed: int = 42
) -> tuple[float, float]:
    """Returns (mean_acc, std_acc) as fractions in [0, 1]."""
    y = np.array([int(d.y) for d in dataset])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    if method == "wl-svm":
        X = _wl_features(dataset, h=wl_h)
        accs = [
            LinearSVC(C=1.0, max_iter=5000, dual="auto")
            .fit(X[tr], y[tr])
            .score(X[te], y[te])
            for tr, te in skf.split(X, y)
        ]
    elif method == "ecfp-rf":
        X = _ecfp_features(dataset)
        accs = [
            RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            .fit(X[tr], y[tr])
            .score(X[te], y[te])
            for tr, te in skf.split(X, y)
        ]
    else:
        raise ValueError(f"Unknown classification baseline: {method!r}")

    return float(np.mean(accs)), float(np.std(accs))


def run_reg_baseline(method: str, train_data, test_data) -> float:
    """Returns test MAE."""
    if method != "ecfp-rf":
        raise ValueError(f"Unknown regression baseline: {method!r}")

    n_train = len(train_data)
    combined = list(train_data) + list(test_data)
    X = _ecfp_features(combined)
    y_tr = np.array([float(d.y.view(-1)[0]) for d in train_data])
    y_te = np.array([float(d.y.view(-1)[0]) for d in test_data])
    X_tr, X_te = X[:n_train], X[n_train:]
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    preds = model.fit(X_tr, y_tr).predict(X_te)
    return float(np.abs(preds - y_te).mean())
