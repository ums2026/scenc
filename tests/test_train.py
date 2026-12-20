import json

import numpy as np
import scipy.sparse as sp
import torch

from scenc.masking import IGNORE
from scenc.model import build_model
from scenc.tokenizer import N_SPECIAL, TokenizerConfig, tokenize_matrix
from scenc.train import TokenData, TrainConfig, batch_cells, make_batch, train
from scenc.trunk import TrunkConfig

N_GENES = 200
VOCAB = N_SPECIAL + N_GENES
SMALL = TrunkConfig(n_layers=2, d_model=32, n_heads=4, d_ff=64)


def _data(n_cells=24, seq_len=32, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.poisson(2.0, size=(n_cells, N_GENES)) * (rng.random((n_cells, N_GENES)) < 0.3)
    out = tokenize_matrix(sp.csr_matrix(dense), dense.sum(1) + 50.0,
                          rng.uniform(0.5, 2, N_GENES), TokenizerConfig(seq_len=seq_len, n_bins=11))
    return TokenData(out["arm_a_tokens"], out["arm_b_genes"], out["arm_b_values"])


def _model(arm, attention_cls, seed=0):
    torch.manual_seed(seed)
    return build_model(arm, VOCAB, 32, 11, SMALL, attention_cls=attention_cls)


def test_batch_order_covers_each_epoch_once_and_is_deterministic():
    n, bs = 10, 4
    order = np.concatenate([batch_cells(n, bs, 0, s) for s in range(5)])  # 20 = two epochs
    assert sorted(order[:10]) == list(range(10)) and sorted(order[10:]) == list(range(10))
    assert not np.array_equal(order[:10], order[10:])
    assert np.array_equal(order, np.concatenate([batch_cells(n, bs, 0, s) for s in range(5)]))


def test_both_arms_get_the_same_cells_and_masked_genes():
    data = _data()
    cfg = TrainConfig(batch_size=6)
    rows = batch_cells(len(data), cfg.batch_size, cfg.seed, 3)
    a = make_batch("A", data, rows, 3, cfg, VOCAB, 11)
    b = make_batch("B", data, rows, 3, cfg, VOCAB, 11)
    for r in range(len(rows)):
        genes_a = set(a["labels"][r][a["labels"][r] != IGNORE].tolist())
        genes_b = set(b["genes"][r][b["labels"][r] != IGNORE].tolist())
        assert genes_a == genes_b


def test_subset_cut_keeps_arms_aligned():
    data = _data(seq_len=32)
    cut = data.subset(np.arange(5), seq_len=8)
    for a, g in zip(cut.arm_a_tokens, cut.arm_b_genes):
        assert sorted(a[a != 0].tolist()) == sorted(g[g != 0].tolist())
        assert list(g[g != 0][1:]) == sorted(g[g != 0][1:])  # Arm B still in token-id order


def test_loss_decreases(torch_attention, tmp_path):
    """Arm A's objective (gene identity over ~200 genes) starts near log(203) and needs more
    steps than Arm B's (11 bins), so this uses a budget that suits the harder arm."""
    for arm in ("A", "B"):
        cfg = TrainConfig(steps=200, batch_size=8, lr=3e-3, warmup_steps=5, schedule="constant",
                          log_path=str(tmp_path / f"{arm}.jsonl"), log_every=0)
        hist = train(_model(arm, torch_attention), _data(), cfg, VOCAB)
        first = np.mean([h["loss"] for h in hist[:5]])
        last = np.mean([h["loss"] for h in hist[-5:]])
        assert last < 0.8 * first, (arm, first, last)
        lines = (tmp_path / f"{arm}.jsonl").read_text().splitlines()
        assert len(lines) == 200 and json.loads(lines[-1])["step"] == 199


def test_resume_matches_uninterrupted(torch_attention, tmp_path):
    def cfg(steps, d):
        return TrainConfig(steps=steps, batch_size=8, lr=3e-3, warmup_steps=3,
                           schedule="constant", checkpoint_dir=str(tmp_path / d),
                           checkpoint_every=4, log_every=0)

    data = _data()
    ref = _model("A", torch_attention)
    train(ref, data, cfg(12, "ref"), VOCAB)

    m = _model("A", torch_attention)
    train(m, data, cfg(6, "run"), VOCAB)  # "interrupted" after step 5; newest checkpoint: step 3
    resumed = _model("A", torch_attention, seed=123)  # fresh weights: must come from the checkpoint
    hist = train(resumed, data, cfg(12, "run"), VOCAB)
    assert hist[0]["step"] == 4
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[k], v, rtol=0, atol=0)
