"""The transformer trunk shared by both arms (M1). SPEC.md section 4: 6 layers, D=256, 4 heads, FF 512.

The trunk takes already-embedded tokens (B, L, D) plus a padding mask and returns contextual token
representations (B, L, D). Everything arm-specific (gene, value and positional embeddings, the
<cls> token, the pretraining heads) lives outside it, so "identical trunk" (SPEC section 3) holds
by construction: both arms instantiate this class from the same TrunkConfig.

Block wiring follows BERT / Geneformer and scGPT: post-LayerNorm residual blocks with a ReLU
feed-forward. See docs/decisions/010-trunk-post-ln-relu.md. `norm_first=True` gives the pre-LN
variant if training turns out to need it; that switch would need its own ADR.

Attention defaults to the hand-written scenc.attention.MultiHeadAttention. The trunk will raise
NotImplementedError until that forward() is written (CLAUDE.md rule 4).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from scenc.attention import MultiHeadAttention


@dataclass(frozen=True)
class TrunkConfig:
    n_layers: int = 6
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.0  # set per run in the training config; 0 here so tests are deterministic
    norm_first: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class TransformerBlock(nn.Module):
    """One encoder block. Submodule names match nn.TransformerEncoderLayer so weights can be
    compared against it one to one.

    post-LN (norm_first=False):  x = norm1(x + drop(attn(x)));  x = norm2(x + drop(ff(x)))
    pre-LN  (norm_first=True):   x = x + drop(attn(norm1(x)));  x = x + drop(ff(norm2(x)))
    where ff(x) = linear2(drop(relu(linear1(x)))).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        norm_first: bool = False,
        attention_cls: type[nn.Module] = MultiHeadAttention,
    ):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = attention_cls(d_model, n_heads, dropout=dropout)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)   # inside the feed-forward, after the activation
        self.dropout1 = nn.Dropout(dropout)  # on the attention branch
        self.dropout2 = nn.Dropout(dropout)  # on the feed-forward branch

    def _attn(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        out, _weights = self.self_attn(x, key_padding_mask=key_padding_mask)
        return self.dropout1(out)

    def _ff(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout2(self.linear2(self.dropout(torch.relu(self.linear1(x)))))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm_first:
            x = x + self._attn(self.norm1(x), key_padding_mask)
            return x + self._ff(self.norm2(x))
        x = self.norm1(x + self._attn(x, key_padding_mask))
        return self.norm2(x + self._ff(x))


class Trunk(nn.Module):
    """A stack of TransformerBlocks.

    forward(x, key_padding_mask):
        x                 (B, L, D) embedded tokens
        key_padding_mask  (B, L) bool, True = padding, or None
        returns           (B, L, D)

    With pre-LN a final LayerNorm is applied (as nn.TransformerEncoder(norm=...) does); with
    post-LN every block already ends in a LayerNorm, so there is none.
    """

    def __init__(self, config: TrunkConfig, attention_cls: type[nn.Module] = MultiHeadAttention):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            TransformerBlock(
                config.d_model, config.n_heads, config.d_ff, config.dropout, config.norm_first,
                attention_cls,
            )
            for _ in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(config.d_model) if config.norm_first else None

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return self.final_norm(x) if self.final_norm is not None else x
