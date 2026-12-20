import numpy as np
import scipy.sparse as sp

from scenc.masking import IGNORE, mask_arm_a, mask_arm_b
from scenc.tokenizer import CLS, MASK, N_SPECIAL, PAD, TokenizerConfig, tokenize_matrix

VOCAB = N_SPECIAL + 300
MASK_VALUE = 51


def _tokens(n_cells=60, seed=0, seq_len=64):
    rng = np.random.default_rng(seed)
    dense = rng.poisson(1.5, size=(n_cells, 300)) * (rng.random((n_cells, 300)) < 0.2)
    out = tokenize_matrix(sp.csr_matrix(dense), dense.sum(1) + 100.0,
                          rng.uniform(0.5, 2, 300), TokenizerConfig(seq_len=seq_len))
    return out, np.arange(n_cells)


def test_both_arms_mask_the_same_genes():
    out, cells = _tokens()
    _, la = mask_arm_a(out["arm_a_tokens"], cells, 7, 0.15, 0, VOCAB)
    _, lb = mask_arm_b(out["arm_b_genes"], out["arm_b_values"], cells, 7, 0.15, 0, MASK_VALUE)
    for r in range(len(cells)):
        genes_a = set(la[r][la[r] != IGNORE].tolist())  # Arm A labels are the genes
        genes_b = set(out["arm_b_genes"][r][lb[r] != IGNORE].tolist())
        assert genes_a == genes_b and genes_a


def test_mask_count_and_positions():
    out, cells = _tokens()
    tokens = out["arm_a_tokens"]
    _, labels = mask_arm_a(tokens, cells, 0, 0.15, 0, VOCAB)
    for r, n in enumerate(out["lengths"]):
        sel = labels[r] != IGNORE
        assert sel.sum() == max(1, round(0.15 * (n - 1)))
        assert not sel[0] and not sel[n:].any()  # never <cls>, never padding
        assert np.array_equal(labels[r][sel], tokens[r][sel])


def test_masks_deterministic_and_change_with_step():
    out, cells = _tokens()
    t = out["arm_a_tokens"]
    a1, l1 = mask_arm_a(t, cells, 3, 0.15, 0, VOCAB)
    a2, l2 = mask_arm_a(t, cells, 3, 0.15, 0, VOCAB)
    assert np.array_equal(a1, a2) and np.array_equal(l1, l2)
    _, l3 = mask_arm_a(t, cells, 4, 0.15, 0, VOCAB)
    assert not np.array_equal(l1, l3)


def test_arm_a_corruption_is_80_10_10():
    out, cells = _tokens(n_cells=400, seq_len=128)
    t = out["arm_a_tokens"]
    x, y = mask_arm_a(t, cells, 0, 0.15, 0, VOCAB)
    sel = y != IGNORE
    masked = (x[sel] == MASK).mean()
    unchanged = (x[sel] == y[sel]).mean()
    random_gene = ((x[sel] != MASK) & (x[sel] != y[sel])).mean()
    assert abs(masked - 0.8) < 0.03 and abs(unchanged - 0.1) < 0.03
    assert abs(random_gene - 0.1) < 0.03
    assert (x[sel] >= N_SPECIAL).sum() + (x[sel] == MASK).sum() == sel.sum()  # no other specials
    assert np.array_equal(x[~sel], t[~sel])  # unmasked positions untouched


def test_arm_b_hides_every_masked_value():
    out, cells = _tokens()
    g, v = out["arm_b_genes"], out["arm_b_values"]
    x, y = mask_arm_b(g, v, cells, 0, 0.15, 0, MASK_VALUE)
    sel = y != IGNORE
    assert np.all(x[sel] == MASK_VALUE)  # the label never appears in the input
    assert np.array_equal(y[sel], v[sel]) and np.array_equal(x[~sel], v[~sel])
    assert np.all(g[:, 0] == CLS) and not sel[:, 0].any() and not sel[g == PAD].any()
