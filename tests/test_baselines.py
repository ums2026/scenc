"""Baselines, and the rule-5 leakage guard: nothing may be fitted or selected using val/test."""

import numpy as np
import pytest
import scipy.sparse as sp

from scenc.baselines import (
    bag_of_genes_baseline,
    hvg_baseline,
    log_normalize,
    pca_baseline,
    select_hvgs,
)
from scenc.tokenizer import N_SPECIAL

TARGET = 10_000.0


def _toy(n_cells=120, n_genes=40, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.poisson(3.0, size=(n_cells, n_genes)) * (rng.random((n_cells, n_genes)) < 0.5)
    total = dense.sum(1) + rng.integers(50, 200, n_cells)
    splits = np.array(["train"] * 80 + ["val"] * 20 + ["test"] * 20)
    return sp.csr_matrix(dense), total.astype(float), splits, np.arange(80)


def test_log_normalize_matches_scanpy_formula():
    X, total, _, _ = _toy()
    got = log_normalize(X, total, TARGET)
    want = np.log1p(X.toarray() / total[:, None] * TARGET)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_log_normalize_rejects_empty_cells():
    with pytest.raises(ValueError, match="zero total counts"):
        log_normalize(sp.csr_matrix(np.zeros((2, 3))), np.zeros(2), TARGET)


def test_pca_is_fitted_on_train_only():
    X, total, splits, train = _toy()
    ln = log_normalize(X, total, TARGET)
    before = pca_baseline(ln, train, 10)
    corrupted = ln.copy()
    corrupted[splits != "train"] = 0.0  # destroy every val/test row
    after = pca_baseline(corrupted, train, 10)
    np.testing.assert_allclose(before[train], after[train], atol=1e-5)


def test_hvgs_are_selected_from_train_only():
    X, total, splits, train = _toy()
    ln = log_normalize(X, total, TARGET)
    before = select_hvgs(ln, train, 10)
    corrupted = ln.copy()
    rng = np.random.default_rng(1)
    corrupted[splits != "train"] = rng.normal(0, 50, corrupted[splits != "train"].shape)
    assert np.array_equal(before, select_hvgs(corrupted, train, 10))


def test_hvgs_do_respond_to_train_cells():
    """Guards the test above from passing vacuously."""
    X, total, _, train = _toy()
    ln = log_normalize(X, total, TARGET)
    bumped = ln.copy()
    bumped[train, 0] = np.random.default_rng(2).normal(0, 50, len(train))
    assert 0 not in select_hvgs(ln, train, 5) and 0 in select_hvgs(bumped, train, 5)


def test_hvg_baseline_shape_and_determinism():
    X, total, _, train = _toy()
    ln = log_normalize(X, total, TARGET)
    out = hvg_baseline(ln, train, 7)
    assert out.shape == (120, 7)
    np.testing.assert_array_equal(out, hvg_baseline(ln, train, 7))


def test_bag_of_genes_averages_gene_rows_only():
    table = np.arange(20 * 3, dtype=np.float32).reshape(20, 3)
    rows = np.array([[2, 5, 6, 0, 0], [2, 8, 0, 0, 0]])  # 2 = <cls>, 0 = <pad>
    got = bag_of_genes_baseline(table, rows, N_SPECIAL)
    np.testing.assert_allclose(got[0], table[[5, 6]].mean(0))
    np.testing.assert_allclose(got[1], table[8])


def test_bag_of_genes_handles_empty_cell():
    table = np.ones((10, 4), dtype=np.float32)
    got = bag_of_genes_baseline(table, np.array([[2, 0, 0]]), N_SPECIAL)
    assert np.all(got == 0)
