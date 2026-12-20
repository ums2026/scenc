"""M2 tokenizer tests. SPEC 'done when': round-trip; Arm A drops zeros and sorts correctly;
Arm B bins per cell, equal-proportion."""

import numpy as np
import pytest
import scipy.sparse as sp

from scenc.tokenizer import (
    CLS,
    N_SPECIAL,
    PAD,
    GeneTokenDict,
    TokenizerConfig,
    bin_cell,
    decode_arm_a,
    decode_arm_b,
    tokenize_cell,
    tokenize_matrix,
)

CFG = TokenizerConfig(seq_len=8, n_bins=51, seed=0)


def _rng(seed=0):
    return np.random.default_rng(seed)


def _random_matrix(n_cells=40, n_genes=60, density=0.3, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.negative_binomial(2, 0.3, size=(n_cells, n_genes)) * (
        rng.random((n_cells, n_genes)) < density
    )
    dense[3] = 0  # a cell with nothing expressed
    total = dense.sum(axis=1) + rng.integers(100, 1000, size=n_cells)
    medians = rng.uniform(0.2, 5.0, size=n_genes)
    return sp.csr_matrix(dense), total.astype(float), medians


# --- token dictionary ---------------------------------------------------------------------


def test_token_dict_specials_then_genes_in_vocab_order(tmp_path):
    vocab = ["ENSG3", "ENSG1", "ENSG2", "ENSG9"]
    d = GeneTokenDict.from_medians(vocab, {"ENSG1": 1.0, "ENSG2": 2.0, "ENSG3": 3.0})
    assert d.genes == ["ENSG3", "ENSG1", "ENSG2"]  # vocab order; genes without a median dropped
    assert d.token_of == {"ENSG3": 3, "ENSG1": 4, "ENSG2": 5}
    assert len(d) == 6 and d.gene_of(4) == "ENSG1"
    with pytest.raises(ValueError):
        d.gene_of(CLS)
    d.save(tmp_path / "t.json")
    assert GeneTokenDict.load(tmp_path / "t.json").token_of == d.token_of


# --- Arm A --------------------------------------------------------------------------------


def test_arm_a_sorts_by_median_normalized_expression_not_raw_counts():
    cols = np.array([0, 1, 2])
    counts = np.array([10.0, 5.0, 1.0])
    medians = np.array([10.0, 1.0, 0.1])  # normalized values proportional to 1, 5, 10
    a, _, _ = tokenize_cell(cols, counts, 100.0, medians, CFG, _rng())
    assert a.tolist() == [CLS, 2 + N_SPECIAL, 1 + N_SPECIAL, 0 + N_SPECIAL]


def test_arm_a_drops_zeros():
    a, bg, _ = tokenize_cell(
        np.array([0, 1, 2, 3]), np.array([0.0, 3.0, 0.0, 1.0]), 10.0, np.ones(4), CFG, _rng()
    )
    assert a.tolist() == [CLS, 1 + N_SPECIAL, 3 + N_SPECIAL]
    assert sorted(bg.tolist()) == sorted(a.tolist())


def test_arm_a_ties_broken_by_token_id():
    a, _, _ = tokenize_cell(np.array([5, 2, 7]), np.array([4.0, 4.0, 4.0]), 50.0, np.ones(8),
                            CFG, _rng())
    assert a.tolist() == [CLS, 2 + N_SPECIAL, 5 + N_SPECIAL, 7 + N_SPECIAL]


def test_arm_a_truncates_to_top_genes():
    cols = np.arange(20)
    counts = np.arange(1, 21, dtype=float)  # gene 19 highest
    a, bg, bv = tokenize_cell(cols, counts, 1000.0, np.ones(20), CFG, _rng())
    assert len(a) == CFG.seq_len
    assert a[1:].tolist() == [c + N_SPECIAL for c in range(19, 12, -1)]
    assert len(bg) == len(bv) == CFG.seq_len


# --- Arm B --------------------------------------------------------------------------------


def test_arm_b_bins_are_equal_proportion_per_cell():
    values = _rng(1).lognormal(size=4900)  # distinct values: no ties
    bins = bin_cell(values, 51, _rng())
    counts = np.bincount(bins, minlength=51)
    assert counts[0] == 0  # bin 0 is never used for an expressed gene
    assert counts[50] == 1  # the cell's maximum sits on the last edge
    assert counts[1:50].min() >= 99 and counts[1:50].max() <= 101  # 4899 / 49 = 99.98 each


def test_arm_b_bins_monotone_in_value():
    values = np.sort(_rng(2).lognormal(size=500))
    bins = bin_cell(values, 51, _rng())
    assert np.all(np.diff(bins) >= 0)
    assert bins.min() == 1 and bins.max() == 50


def test_arm_b_bins_are_per_cell():
    """The same raw value lands in different bins in cells with different distributions."""
    low = bin_cell(np.array([1.0, 2.0, 3.0, 50.0]), 51, _rng())
    high = bin_cell(np.array([50.0, 60.0, 70.0, 80.0]), 51, _rng())
    assert low[-1] == 50 and high[0] == 1


def test_arm_b_ties_spread_reproducibly_like_scgpt():
    ones = np.ones(200)  # typical of 10x: many genes with a count of 1
    a = bin_cell(ones, 51, _rng(5))
    assert np.array_equal(a, bin_cell(ones, 51, _rng(5)))
    assert len(np.unique(a)) > 40  # spread over the bins all the tied edges span


def test_arm_b_bins_use_all_expressed_genes_before_truncation():
    cols = np.arange(200)
    counts = _rng(3).lognormal(size=200) * 10
    medians = np.ones(200)
    _, bg, bv = tokenize_cell(cols, counts, 5000.0, medians, CFG, _rng(7))
    full = bin_cell(counts, CFG.n_bins, _rng(7))
    kept = bg[1:] - N_SPECIAL
    assert np.array_equal(bv[1:], full[kept])
    assert bv[1:].min() > 40  # the top genes sit in the top bins of the whole cell


def test_arm_b_genes_sorted_by_id_with_cls_value_zero():
    cols = np.array([9, 3, 6, 1])
    _, bg, bv = tokenize_cell(cols, np.array([1.0, 8.0, 2.0, 5.0]), 50.0, np.ones(10), CFG, _rng())
    assert bg.tolist() == [CLS] + [c + N_SPECIAL for c in (1, 3, 6, 9)]
    assert bv[0] == 0 and bv[1:].min() >= 1


# --- both arms ----------------------------------------------------------------------------


def test_both_arms_keep_identical_genes_per_cell():
    X, total, med = _random_matrix()
    out = tokenize_matrix(X, total, med, CFG)
    for a, b in zip(out["arm_a_tokens"], out["arm_b_genes"]):
        assert sorted(a[a != PAD].tolist()) == sorted(b[b != PAD].tolist())


def test_both_arms_invariant_to_scaling_a_cells_counts():
    """Neither arm sees library size directly: x3 counts and x3 depth give identical tokens."""
    X, total, med = _random_matrix()
    base = tokenize_matrix(X, total, med, CFG)
    scaled = tokenize_matrix(X * 3, total * 3, med, CFG)
    for k in base:
        assert np.array_equal(base[k], scaled[k]), k


def test_excluded_genes_removed_before_ranking_and_binning():
    X, total, med = _random_matrix(seed=4)
    exclude = np.zeros(X.shape[1], dtype=bool)
    exclude[::7] = True
    got = tokenize_matrix(X, total, med, CFG, exclude=exclude)
    zeroed = X.toarray()
    zeroed[:, exclude] = 0
    want = tokenize_matrix(sp.csr_matrix(zeroed), total, med, CFG)
    for k in got:
        assert np.array_equal(got[k], want[k]), k
    excluded_tokens = set((np.flatnonzero(exclude) + N_SPECIAL).tolist())
    assert not excluded_tokens & set(got["arm_a_tokens"].ravel().tolist())


def test_padding_lengths_and_empty_cell():
    X, total, med = _random_matrix()
    out = tokenize_matrix(X, total, med, CFG)
    for k in ("arm_a_tokens", "arm_b_genes", "arm_b_values"):
        arr = out[k]
        for row, n in zip(arr, out["lengths"]):
            assert np.all(row[n:] == PAD)
    assert out["lengths"][3] == 1 and out["arm_a_tokens"][3, 0] == CLS  # nothing expressed
    assert np.all(out["arm_a_tokens"][:, 0] == CLS)


def test_deterministic():
    X, total, med = _random_matrix()
    a, b = tokenize_matrix(X, total, med, CFG), tokenize_matrix(X, total, med, CFG)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_round_trip_through_disk_and_decoding(tmp_path):
    X, total, med = _random_matrix()
    genes = [f"ENSG{i:011d}" for i in range(X.shape[1])]
    td = GeneTokenDict(genes)
    mem = tokenize_matrix(X, total, med, CFG)
    tokenize_matrix(X, total, med, CFG, out_dir=tmp_path)
    for k in mem:
        assert np.array_equal(np.load(tmp_path / f"{k}.npy"), mem[k]), k

    dense = X.toarray()
    for i in range(X.shape[0]):
        expressed = {genes[j] for j in np.flatnonzero(dense[i])}
        a = decode_arm_a(mem["arm_a_tokens"][i], td)
        b = decode_arm_b(mem["arm_b_genes"][i], mem["arm_b_values"][i], td)
        assert set(a) == set(b) <= expressed
        assert len(a) == min(len(expressed), CFG.seq_len - 1)
        # Arm A order is median-normalized expression, descending
        norm = [dense[i, genes.index(g)] / med[genes.index(g)] for g in a]
        assert norm == sorted(norm, reverse=True)
