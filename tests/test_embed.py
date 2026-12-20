import numpy as np
import pytest
import scipy.sparse as sp
import torch

from scenc.embed import embed_cells, load_checkpoint_model
from scenc.model import build_model
from scenc.tokenizer import N_SPECIAL, TokenizerConfig, tokenize_matrix
from scenc.train import TokenData
from scenc.trunk import TrunkConfig

N_GENES = 80
VOCAB = N_SPECIAL + N_GENES
SMALL = TrunkConfig(n_layers=2, d_model=16, n_heads=4, d_ff=32)


def _data(n_cells=23, seq_len=16, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.poisson(2.0, size=(n_cells, N_GENES)) * (rng.random((n_cells, N_GENES)) < 0.3)
    dense[0, :] = 0
    dense[0, 5] = 3  # a cell with a single gene: mean pooling must not divide by zero
    out = tokenize_matrix(sp.csr_matrix(dense), dense.sum(1) + 50.0,
                          rng.uniform(0.5, 2, N_GENES), TokenizerConfig(seq_len=seq_len, n_bins=11))
    return TokenData(out["arm_a_tokens"], out["arm_b_genes"], out["arm_b_values"])


def _model(arm, attention_cls, seed=0):
    torch.manual_seed(seed)
    return build_model(arm, VOCAB, 16, 11, SMALL, attention_cls=attention_cls)


@pytest.mark.parametrize("arm", ["A", "B"])
@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_shape_and_finite(arm, pooling, torch_attention):
    data = _data()
    X = embed_cells(_model(arm, torch_attention), data, batch_size=8, pooling=pooling)
    assert X.shape == (len(data), SMALL.d_model) and np.all(np.isfinite(X))


@pytest.mark.parametrize("arm", ["A", "B"])
def test_batching_does_not_change_embeddings(arm, torch_attention):
    """Row i must be cell i whatever the batch size: SPEC section 8's cell-order warning."""
    data = _data()
    m = _model(arm, torch_attention)
    a = embed_cells(m, data, batch_size=4)
    b = embed_cells(m, data, batch_size=len(data))
    np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("arm", ["A", "B"])
def test_row_order_follows_input_order(arm, torch_attention):
    data = _data()
    m = _model(arm, torch_attention)
    full = embed_cells(m, data, batch_size=8)
    perm = np.array([7, 0, 3, 19])
    sub = embed_cells(m, data.subset(perm), batch_size=8)
    np.testing.assert_allclose(sub, full[perm], atol=1e-5)


def test_mean_pooling_ignores_padding_and_cls(torch_attention):
    data = _data()
    m = _model("A", torch_attention).eval()
    X = embed_cells(m, data, pooling="mean")
    tokens = torch.from_numpy(data.arm_a_tokens.astype(np.int64))
    with torch.no_grad():
        h, _ = m.encode(tokens)
    for i in range(3):
        genes = tokens[i] >= N_SPECIAL
        np.testing.assert_allclose(X[i], h[i][genes].mean(0).numpy(), atol=1e-5)


def test_cls_pooling_is_the_cls_position(torch_attention):
    data = _data()
    m = _model("B", torch_attention).eval()
    X = embed_cells(m, data, pooling="cls")
    with torch.no_grad():
        h, _ = m.encode(torch.from_numpy(data.arm_b_genes.astype(np.int64)),
                        torch.from_numpy(data.arm_b_values.astype(np.int64)))
    np.testing.assert_allclose(X, h[:, 0].numpy(), atol=1e-5)


def test_unknown_pooling(torch_attention):
    with pytest.raises(ValueError, match="pooling must be"):
        embed_cells(_model("A", torch_attention), _data(), pooling="max")


def test_embeddings_are_frozen(torch_attention):
    """embed_cells must not change the model or leave gradients behind."""
    m = _model("A", torch_attention)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    embed_cells(m, _data())
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert all(p.grad is None for p in m.parameters())


def test_load_checkpoint_model_roundtrip(tmp_path, torch_attention):
    m = _model("A", torch_attention, seed=1)
    torch.save({"step": 5, "payload": {"model": m.state_dict()}}, tmp_path / "c.pt")
    loaded = load_checkpoint_model(tmp_path / "c.pt", "A", VOCAB, 16, 11, SMALL, torch_attention)
    for k, v in m.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
