"""Gene medians: correctness, and the leakage guard required by CLAUDE.md rule 5."""

import numpy as np
import pytest
import scipy.sparse as sp

from scenc.medians import gene_medians_from_split, nonzero_medians

TARGET = 10_000.0


def _toy(seed=0, n_cells=200, n_genes=30, density=0.3):
    rng = np.random.default_rng(seed)
    dense = rng.poisson(3.0, size=(n_cells, n_genes)) * (rng.random((n_cells, n_genes)) < density)
    dense[:, -1] = 0  # one gene that is never expressed
    total = dense.sum(axis=1) + rng.integers(50, 500, size=n_cells)  # depth includes non-vocab genes
    split = rng.choice(["train", "val", "test"], size=n_cells, p=[0.6, 0.2, 0.2])
    genes = [f"ENSG{i:011d}" for i in range(n_genes)]
    return sp.csr_matrix(dense), total, split, genes


def test_nonzero_medians_matches_naive():
    X, total, _, _ = _toy()
    dense = X.toarray().astype(float)
    norm = dense / total[:, None] * TARGET
    want = np.array([np.median(c[c > 0]) if (c > 0).any() else np.nan for c in norm.T])
    got = nonzero_medians(X, total, TARGET)
    np.testing.assert_allclose(got, want, equal_nan=True)


def test_zeros_are_excluded():
    X = sp.csr_matrix(np.array([[0, 4], [0, 0], [2, 0], [0, 0]]))
    total = np.array([10, 10, 10, 10])
    got = nonzero_medians(X, total, 10.0)
    np.testing.assert_allclose(got, [2.0, 4.0])  # median ignores the zeros entirely


def test_medians_unchanged_when_val_and_test_cells_removed():
    """The required leakage test: deleting every non-train cell must not change the medians."""
    X, total, split, genes = _toy()
    full = gene_medians_from_split(X, total, genes, split, TARGET)
    train = split == "train"
    only_train = gene_medians_from_split(X[train], total[train], genes, split[train], TARGET)
    assert full == only_train


def test_medians_ignore_val_and_test_values():
    """Arbitrarily corrupting val/test cells (counts and depth) must not move any median."""
    X, total, split, genes = _toy()
    before = gene_medians_from_split(X, total, genes, split, TARGET)
    dense = X.toarray()
    held = split != "train"
    dense[held] = 999
    total2 = total.copy()
    total2[held] = 1
    after = gene_medians_from_split(sp.csr_matrix(dense), total2, genes, split, TARGET)
    assert before == after


def test_medians_do_respond_to_train_cells():
    """Guards the two tests above from passing vacuously."""
    X, total, split, genes = _toy()
    before = gene_medians_from_split(X, total, genes, split, TARGET)
    dense = X.toarray()
    dense[split == "train", 0] = 50
    after = gene_medians_from_split(sp.csr_matrix(dense), total, genes, split, TARGET)
    assert before[genes[0]] != after[genes[0]]


def test_never_expressed_genes_are_omitted():
    X, total, split, genes = _toy()
    got = gene_medians_from_split(X, total, genes, split, TARGET)
    assert genes[-1] not in got
    assert all(np.isfinite(v) and v > 0 for v in got.values())


def test_no_training_cells_is_an_error():
    X, total, split, genes = _toy()
    with pytest.raises(ValueError, match="no training cells"):
        gene_medians_from_split(X, total, genes, np.full(len(split), "test"), TARGET)
