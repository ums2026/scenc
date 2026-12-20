"""Shared test helpers."""

import pytest
from torch import nn


class TorchAttention(nn.Module):
    """Test-only adapter: nn.MultiheadAttention behind scenc.attention.MultiHeadAttention's
    interface, so model and training code can be tested while the hand-written attention (M1)
    is reserved for the owner. Not a replacement for M1, and not used outside tests/."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, bias=bias,
                                         batch_first=True)

    def forward(self, x, key_padding_mask=None):
        return self.mha(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)


@pytest.fixture
def torch_attention():
    return TorchAttention
