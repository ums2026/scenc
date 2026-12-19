"""M1 equivalence test: the hand-written MultiHeadAttention must match nn.MultiheadAttention.

Every test that calls forward() carries RESERVED: a strict xfail that only tolerates
NotImplementedError. So, while the body is the stub, CI stays green; an implementation that is
wrong fails loudly (any other error, or a mismatch, is a real failure); and once the
implementation is right, strict mode turns the pass into a failure that says "delete the
RESERVED marker". See docs/decisions/009-attention-test-strict-xfail.md.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scenc.attention import MultiHeadAttention

RESERVED = pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="M1 attention is reserved for the owner; delete RESERVED once forward() is written",
)

# (batch, seq_len, embed_dim, num_heads). The last row is the SPEC.md section 4 configuration.
SHAPES = [(1, 1, 8, 1), (2, 5, 8, 2), (3, 7, 12, 3), (2, 16, 32, 4), (2, 512, 256, 4)]


def _pair(embed_dim, num_heads, dtype=torch.float64, dropout=0.0, bias=True, seed=0):
    """A reference nn.MultiheadAttention and our module carrying identical weights, in eval mode."""
    torch.manual_seed(seed)
    ref = nn.MultiheadAttention(
        embed_dim, num_heads, dropout=dropout, bias=bias, batch_first=True, dtype=dtype
    )
    # nn.MultiheadAttention initializes its biases to zero; randomize them so bias bugs show up.
    if bias:
        with torch.no_grad():
            ref.in_proj_bias.normal_()
            ref.out_proj.bias.normal_()
    mine = MultiHeadAttention(embed_dim, num_heads, dropout=dropout, bias=bias).to(dtype)
    mine.load_from_torch(ref)
    return ref.eval(), mine.eval()


def _ref(ref, x, mask=None):
    return ref(x, x, x, key_padding_mask=mask, need_weights=True, average_attn_weights=False)


def _padding_mask(batch, seq_len, seed=0):
    """True = padding. Lengths are random in [1, seq_len]; the first sequence is full and the
    last is cut to half length, so every mask with batch >= 2 and seq_len >= 2 has padding."""
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, seq_len + 1, (batch,), generator=g)
    lengths[0] = seq_len
    if batch > 1:
        lengths[-1] = max(1, seq_len // 2)
    return torch.arange(seq_len)[None, :] >= lengths[:, None]


def _tol(dtype):
    return {"rtol": 1e-10, "atol": 1e-10} if dtype == torch.float64 else {"rtol": 1e-5, "atol": 1e-5}


# --- scaffolding: runs today, no forward() needed --------------------------------------------


def test_rejects_embed_dim_not_divisible_by_heads():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(10, 3)


def test_parameter_layout():
    m = MultiHeadAttention(256, 4)
    assert m.head_dim == 64
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        assert getattr(m, name).weight.shape == (256, 256)
    # Same parameter count as the PyTorch module it replaces.
    ref = nn.MultiheadAttention(256, 4)
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in ref.parameters())


def test_load_from_torch_copies_every_weight():
    ref, mine = _pair(8, 2)
    wq, wk, wv = ref.in_proj_weight.chunk(3)
    bq, bk, bv = ref.in_proj_bias.chunk(3)
    assert torch.equal(mine.q_proj.weight, wq) and torch.equal(mine.q_proj.bias, bq)
    assert torch.equal(mine.k_proj.weight, wk) and torch.equal(mine.k_proj.bias, bk)
    assert torch.equal(mine.v_proj.weight, wv) and torch.equal(mine.v_proj.bias, bv)
    assert torch.equal(mine.out_proj.weight, ref.out_proj.weight)
    assert torch.equal(mine.out_proj.bias, ref.out_proj.bias)


# --- equivalence: needs the owner's forward() -------------------------------------------------


@RESERVED
@pytest.mark.parametrize("batch,seq_len,embed_dim,num_heads", SHAPES)
def test_output_shapes(batch, seq_len, embed_dim, num_heads):
    _, mine = _pair(embed_dim, num_heads, dtype=torch.float32)
    out, weights = mine(torch.randn(batch, seq_len, embed_dim))
    assert out.shape == (batch, seq_len, embed_dim)
    assert weights.shape == (batch, num_heads, seq_len, seq_len)


@RESERVED
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("batch,seq_len,embed_dim,num_heads", SHAPES)
def test_matches_torch(batch, seq_len, embed_dim, num_heads, dtype):
    ref, mine = _pair(embed_dim, num_heads, dtype=dtype)
    x = torch.randn(batch, seq_len, embed_dim, dtype=dtype)
    want_out, want_w = _ref(ref, x)
    out, w = mine(x)
    torch.testing.assert_close(out, want_out, **_tol(dtype))
    torch.testing.assert_close(w, want_w, **_tol(dtype))


@RESERVED
@pytest.mark.parametrize("batch,seq_len,embed_dim,num_heads", SHAPES[1:])
def test_matches_torch_with_key_padding_mask(batch, seq_len, embed_dim, num_heads):
    ref, mine = _pair(embed_dim, num_heads)
    x = torch.randn(batch, seq_len, embed_dim, dtype=torch.float64)
    mask = _padding_mask(batch, seq_len)
    want_out, want_w = _ref(ref, x, mask)
    out, w = mine(x, key_padding_mask=mask)
    torch.testing.assert_close(out, want_out, **_tol(torch.float64))
    torch.testing.assert_close(w, want_w, **_tol(torch.float64))


@RESERVED
def test_weights_are_distributions_with_zero_on_padding():
    _, mine = _pair(16, 4)
    mask = _padding_mask(3, 9)
    _, w = mine(torch.randn(3, 9, 16, dtype=torch.float64), key_padding_mask=mask)
    torch.testing.assert_close(w.sum(-1), torch.ones(3, 4, 9, dtype=torch.float64))
    assert (w >= 0).all()
    assert (w.masked_select(mask[:, None, None, :].expand_as(w)) == 0).all()


@RESERVED
def test_padding_content_cannot_leak_into_real_tokens():
    """Appending padded positions full of garbage must not change outputs at real positions.

    This is the property the model actually relies on (sequences are variable length because
    zeros are dropped), stated without reference to PyTorch.
    """
    _, mine = _pair(16, 4)
    x = torch.randn(2, 6, 16, dtype=torch.float64)
    out_short, _ = mine(x)
    garbage = 1e3 * torch.randn(2, 4, 16, dtype=torch.float64)
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[:, 6:] = True
    out_long, _ = mine(torch.cat([x, garbage], dim=1), key_padding_mask=mask)
    torch.testing.assert_close(out_long[:, :6], out_short, **_tol(torch.float64))


@RESERVED
def test_gradients_match_torch():
    ref, mine = _pair(32, 4)
    x_ref = torch.randn(2, 11, 32, dtype=torch.float64, requires_grad=True)
    x_mine = x_ref.detach().clone().requires_grad_(True)
    mask = _padding_mask(2, 11)
    upstream = torch.randn(2, 11, 32, dtype=torch.float64)

    (_ref(ref, x_ref, mask)[0] * upstream).sum().backward()
    (mine(x_mine, key_padding_mask=mask)[0] * upstream).sum().backward()

    torch.testing.assert_close(x_mine.grad, x_ref.grad, **_tol(torch.float64))
    gq, gk, gv = ref.in_proj_weight.grad.chunk(3)
    torch.testing.assert_close(mine.q_proj.weight.grad, gq, **_tol(torch.float64))
    torch.testing.assert_close(mine.k_proj.weight.grad, gk, **_tol(torch.float64))
    torch.testing.assert_close(mine.v_proj.weight.grad, gv, **_tol(torch.float64))
    torch.testing.assert_close(mine.out_proj.weight.grad, ref.out_proj.weight.grad,
                               **_tol(torch.float64))


@RESERVED
def test_no_bias_variant_matches_torch():
    ref, mine = _pair(16, 2, bias=False)
    x = torch.randn(2, 5, 16, dtype=torch.float64)
    torch.testing.assert_close(mine(x)[0], _ref(ref, x)[0], **_tol(torch.float64))


@RESERVED
def test_dropout_is_off_in_eval_mode():
    ref, mine = _pair(16, 4, dropout=0.5)
    x = torch.randn(2, 5, 16, dtype=torch.float64)
    torch.testing.assert_close(mine(x)[0], _ref(ref, x)[0], **_tol(torch.float64))


@RESERVED
def test_dropout_is_on_in_train_mode():
    _, mine = _pair(16, 4, dropout=0.5)
    x = torch.randn(2, 5, 16, dtype=torch.float64)
    eval_out = mine(x)[0]
    mine.train()
    torch.manual_seed(1)
    assert not torch.allclose(mine(x)[0], eval_out)


@RESERVED
def test_hand_written_not_delegated(monkeypatch):
    """forward() must not call PyTorch's attention kernels: that is the point of M1."""

    def forbidden(*args, **kwargs):
        raise AssertionError("forward() called a PyTorch attention kernel; write it by hand")

    monkeypatch.setattr(F, "scaled_dot_product_attention", forbidden)
    monkeypatch.setattr(F, "multi_head_attention_forward", forbidden)
    monkeypatch.setattr(nn.MultiheadAttention, "forward", forbidden)
    _, mine = _pair(8, 2)
    # The patches above miss a kernel imported under another name, so also inspect the aten ops
    # that actually ran.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        mine(torch.randn(1, 3, 8, dtype=torch.float64))
    fused = {e.name for e in prof.events()
             if "scaled_dot_product" in e.name or "multi_head_attention" in e.name}
    assert not fused, f"forward() used fused attention ops: {sorted(fused)}"
