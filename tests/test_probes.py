"""Probe tests: the estimators must be fitted on train only, and must detect real signal."""

import numpy as np
import pytest

from scenc.probes import (
    cell_type_probe,
    magnitude_probe,
    run_probes,
    split_masks,
    total_counts_probe,
)

N = 300


def _splits(seed=0):
    rng = np.random.default_rng(seed)
    s = np.array(["train"] * 200 + ["val"] * 50 + ["test"] * 50)
    return s[rng.permutation(N)]


def _separable(seed=0, d=8, k=3):
    """Labels linearly separable from X, so a working probe must score high."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, N)
    centers = rng.normal(0, 4, (k, d))
    return centers[y] + rng.normal(0, 0.5, (N, d)), np.array([f"type{i}" for i in y])


def test_cell_type_probe_recovers_separable_labels():
    X, y = _separable()
    res = cell_type_probe(X, y, _splits())
    assert res["test_macro_f1"] > 0.95 and res["C"] in (0.01, 0.1, 1.0, 10.0)


def test_cell_type_probe_scores_near_zero_on_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(N, 8))
    y = np.array([f"type{i}" for i in rng.integers(0, 3, N)])
    assert cell_type_probe(X, y, _splits())["test_macro_f1"] < 0.5


def test_probe_is_fitted_on_train_only():
    """Corrupting val rows can change which C wins, but never the fit for a given C: with the
    grid pinned to one value, test scores must be identical."""
    import scenc.probes as probes_mod

    X, y = _separable()
    splits = _splits()
    original = probes_mod.C_GRID
    probes_mod.C_GRID = (1.0,)
    try:
        before = cell_type_probe(X, y, splits)
        corrupted = X.copy()
        corrupted[splits != "train"] += 100.0
        after = cell_type_probe(corrupted, y, splits)
        assert before["test_macro_f1"] != after["test_macro_f1"]  # test rows moved, as expected
        shuffled = X.copy()
        shuffled[splits == "val"] = np.random.default_rng(5).normal(size=(sum(splits == "val"), 8))
        assert cell_type_probe(shuffled, y, splits)["test_macro_f1"] == before["test_macro_f1"]
    finally:
        probes_mod.C_GRID = original


def test_magnitude_probe_recovers_linear_targets():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(N, 10))
    W = rng.normal(size=(10, 4))
    targets = X @ W + rng.normal(0, 0.1, (N, 4))
    res = magnitude_probe(X, targets, _splits())
    assert res["test_mean_pearson"] > 0.9 and res["test_mean_r2"] > 0.8 and res["n_genes"] == 4


def test_magnitude_probe_near_zero_without_signal():
    rng = np.random.default_rng(3)
    res = magnitude_probe(rng.normal(size=(N, 10)), rng.normal(size=(N, 4)), _splits())
    assert abs(res["test_mean_pearson"]) < 0.3
    assert res["test_mean_r2"] < 0.1


def test_constant_gene_gives_nan_not_crash():
    rng = np.random.default_rng(4)
    targets = np.column_stack([rng.normal(size=N), np.ones(N)])
    res = magnitude_probe(rng.normal(size=(N, 5)), targets, _splits())
    assert np.isfinite(res["test_mean_pearson"])  # nanmean skips the constant column


def test_total_counts_probe_is_marked_secondary():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(N, 6))
    counts = np.expm1(X[:, 0] * 0.5 + 8).clip(10)
    res = total_counts_probe(X, counts, _splits())
    assert res["secondary"] is True and res["test_pearson"] > 0.8


def test_run_probes_checks_row_counts():
    X, y = _separable()
    with pytest.raises(ValueError, match="labels has"):
        run_probes(X, y[:-1], _splits(), None, None)


def test_split_masks_partition():
    s = _splits()
    idx = split_masks(s)
    assert sum(len(v) for v in idx.values()) == N
    assert len(set(np.concatenate(list(idx.values())).tolist())) == N
