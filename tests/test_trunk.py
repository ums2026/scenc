"""Trunk wiring tests (M1).

The trunk's default attention is the owner's hand-written module, which is reserved. To test the
trunk's own wiring now, most tests build it with TorchAttention, a thin adapter that gives
nn.MultiheadAttention the same interface. TorchAttention lives here in tests/ only; it is not a
replacement for M1. The one test that uses the owner's module is RESERVED (strict xfail) like
tests/test_attention.py.
"""

import pytest
import torch
from torch import nn

from scenc.attention import MultiHeadAttention
from scenc.trunk import TransformerBlock, Trunk, TrunkConfig

RESERVED = pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="M1 attention is reserved for the owner; delete RESERVED once forward() is written",
)
TOL = {"rtol": 1e-10, "atol": 1e-10}
SMALL = TrunkConfig(n_layers=3, d_model=32, n_heads=4, d_ff=64)


class TorchAttention(nn.Module):
    """Test-only adapter: nn.MultiheadAttention behind MultiHeadAttention's interface."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, bias=bias,
                                         batch_first=True)

    def forward(self, x, key_padding_mask=None):
        return self.mha(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)


def _reference_encoder(cfg: TrunkConfig, seed=0):
    torch.manual_seed(seed)
    layer = nn.TransformerEncoderLayer(
        cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout, activation="relu",
        batch_first=True, norm_first=cfg.norm_first,
    )
    norm = nn.LayerNorm(cfg.d_model) if cfg.norm_first else None
    enc = nn.TransformerEncoder(layer, cfg.n_layers, norm=norm, enable_nested_tensor=False)
    with torch.no_grad():  # randomize biases and norm affine params so wiring bugs show up
        for name, p in enc.named_parameters():
            if "bias" in name or "norm" in name:
                p.normal_()
    return enc.double().eval()


@torch.no_grad()
def _copy_block(block: TransformerBlock, ref: nn.TransformerEncoderLayer):
    if isinstance(block.self_attn, TorchAttention):
        block.self_attn.mha.load_state_dict(ref.self_attn.state_dict())
    else:
        block.self_attn.load_from_torch(ref.self_attn)
    for name in ("linear1", "linear2", "norm1", "norm2"):
        getattr(block, name).load_state_dict(getattr(ref, name).state_dict())


def _matching_pair(cfg, attention_cls=TorchAttention):
    ref = _reference_encoder(cfg)
    trunk = Trunk(cfg, attention_cls=attention_cls).double().eval()
    for block, ref_layer in zip(trunk.layers, ref.layers):
        _copy_block(block, ref_layer)
    if cfg.norm_first:
        trunk.final_norm.load_state_dict(ref.norm.state_dict())
    return ref, trunk


def _mask(batch, seq_len):
    lengths = torch.linspace(seq_len, max(1, seq_len // 3), batch).round().long()
    return torch.arange(seq_len)[None, :] >= lengths[:, None]


def test_spec_parameter_count():
    """SPEC section 4: per layer, attention 4(D^2 + D), FF 2*D*F + F + D, two LayerNorms 4D."""
    cfg = TrunkConfig()
    trunk = Trunk(cfg)
    d, f = cfg.d_model, cfg.d_ff
    per_layer = 4 * (d * d + d) + (2 * d * f + f + d) + 4 * d
    assert sum(p.numel() for p in trunk.parameters()) == cfg.n_layers * per_layer == 3_162_624


def test_default_attention_is_the_hand_written_module():
    trunk = Trunk(SMALL)
    assert all(isinstance(b.self_attn, MultiHeadAttention) for b in trunk.layers)


@pytest.mark.parametrize("norm_first", [False, True])
def test_matches_torch_transformer_encoder(norm_first):
    cfg = TrunkConfig(**{**SMALL.to_dict(), "norm_first": norm_first})
    ref, trunk = _matching_pair(cfg)
    x = torch.randn(3, 9, cfg.d_model, dtype=torch.float64)
    mask = _mask(3, 9)
    torch.testing.assert_close(trunk(x), ref(x), **TOL)
    torch.testing.assert_close(
        trunk(x, key_padding_mask=mask), ref(x, src_key_padding_mask=mask), **TOL
    )


@pytest.mark.parametrize("norm_first", [False, True])
def test_padding_content_cannot_leak_into_real_tokens(norm_first):
    cfg = TrunkConfig(**{**SMALL.to_dict(), "norm_first": norm_first})
    trunk = Trunk(cfg, attention_cls=TorchAttention).double().eval()
    x = torch.randn(2, 6, cfg.d_model, dtype=torch.float64)
    garbage = 1e3 * torch.randn(2, 5, cfg.d_model, dtype=torch.float64)
    mask = torch.zeros(2, 11, dtype=torch.bool)
    mask[:, 6:] = True
    out_long = trunk(torch.cat([x, garbage], dim=1), key_padding_mask=mask)
    torch.testing.assert_close(out_long[:, :6], trunk(x), **TOL)


def test_every_parameter_receives_gradient():
    trunk = Trunk(SMALL, attention_cls=TorchAttention)
    trunk(torch.randn(2, 7, SMALL.d_model), key_padding_mask=_mask(2, 7)).pow(2).sum().backward()
    dead = [n for n, p in trunk.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not dead, dead


def test_dropout_only_in_train_mode():
    cfg = TrunkConfig(**{**SMALL.to_dict(), "dropout": 0.3})
    trunk = Trunk(cfg, attention_cls=TorchAttention).double()
    x = torch.randn(2, 5, cfg.d_model, dtype=torch.float64)
    trunk.eval()
    torch.testing.assert_close(trunk(x), trunk(x), **TOL)
    trunk.train()
    assert not torch.allclose(trunk(x), trunk(x))


def test_same_seed_same_weights():
    torch.manual_seed(7)
    a = Trunk(SMALL).state_dict()
    torch.manual_seed(7)
    b = Trunk(SMALL).state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_config_roundtrip():
    assert TrunkConfig(**TrunkConfig().to_dict()) == TrunkConfig()


@RESERVED
@pytest.mark.parametrize("norm_first", [False, True])
def test_hand_written_trunk_matches_torch_transformer_encoder(norm_first):
    """End to end with the owner's attention: the whole trunk equals nn.TransformerEncoder."""
    cfg = TrunkConfig(**{**SMALL.to_dict(), "norm_first": norm_first})
    ref, trunk = _matching_pair(cfg, attention_cls=MultiHeadAttention)
    x = torch.randn(3, 9, cfg.d_model, dtype=torch.float64)
    mask = _mask(3, 9)
    torch.testing.assert_close(
        trunk(x, key_padding_mask=mask), ref(x, src_key_padding_mask=mask), **TOL
    )
