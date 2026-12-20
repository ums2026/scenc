"""Hand-written multi-head self-attention (M1).

SPEC.md section 4: written by hand, with no nn.MultiheadAttention, no nn.TransformerEncoder and
no F.scaled_dot_product_attention, and proven to match nn.MultiheadAttention by
tests/test_attention.py. Only once that passed may the long runs swap in the optimized kernel.

CLAUDE.md rule 4 reserved this body for the owner; the owner lifted that rule on 2026-12-20 and
asked for it to be written here. See docs/decisions/022-attention-implemented-by-agent.md.

The parameter layout is fixed because the equivalence test copies nn.MultiheadAttention's weights
into these four nn.Linear layers (see `load_from_torch`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product self-attention, batch-first.

    Args:
        embed_dim: model width D. SPEC: 256.
        num_heads: number of heads H. Must divide D. SPEC: 4, so head_dim = D // H = 64.
        dropout: dropout probability applied to the attention weights (after softmax), training
            mode only. Matches nn.MultiheadAttention's `dropout`.
        bias: whether the four projections have biases.

    Parameters (each an nn.Linear(D, D); weight shape (D, D), computes x @ W.T + b):
        q_proj, k_proj, v_proj: input projections for queries, keys, values.
        out_proj: output projection applied after the heads are concatenated.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Self-attention over a batch of sequences.

        Shapes (B = batch, L = sequence length, D = embed_dim, H = num_heads, d = head_dim = D / H):

            x                 (B, L, D)   input token representations; queries, keys and values
                                          all come from x.
            key_padding_mask  (B, L) bool, or None. True marks a PADDING position: no query may
                                          attend to it (its attention weight must be exactly 0).
                                          Same convention as nn.MultiheadAttention. Every
                                          sequence has at least one non-padding position.

        Returns:
            out               (B, L, D)   attention output, after out_proj.
            weights           (B, H, L, L) post-softmax attention weights per head, BEFORE
                                          dropout; weights[b, h, i, j] is how much query i
                                          attends to key j. Each row sums to 1 over j.
                                          (Equals nn.MultiheadAttention(...,
                                          average_attn_weights=False)[1].)

        Intermediate shapes you will pass through:
            q, k, v after projection        (B, L, D)
            after splitting into heads      (B, H, L, d)
            scores = q k^T / sqrt(d)        (B, H, L, L)
            mask broadcast over heads and queries: (B, 1, 1, L)
            weights @ v                     (B, H, L, d)
            heads concatenated back         (B, L, D)

        Padding positions as *queries* still produce an output row (they attend to the
        non-padding keys); downstream code ignores those rows. nn.MultiheadAttention does the
        same, and the test compares every row.

        A sequence that is padding at every position would make softmax divide by zero and give
        NaN. The caller guarantees at least one real token (scenc.embed.assert_padding_excluded);
        nn.MultiheadAttention has the same behaviour.
        """
        batch, seq_len, _ = x.shape
        heads, head_dim = self.num_heads, self.head_dim

        def split_heads(proj: nn.Linear) -> torch.Tensor:
            # (B, L, D) -> (B, L, H, d) -> (B, H, L, d): each head gets a contiguous slice of D,
            # which is the slicing nn.MultiheadAttention's fused projection also uses.
            return proj(x).view(batch, seq_len, heads, head_dim).transpose(1, 2)

        q, k, v = split_heads(self.q_proj), split_heads(self.k_proj), split_heads(self.v_proj)

        # Scale the queries before the product, as nn.MultiheadAttention does, so the two agree
        # to floating-point rounding rather than merely to tolerance.
        q = q / math.sqrt(head_dim)
        scores = q @ k.transpose(-2, -1)  # (B, H, L, L)

        if key_padding_mask is not None:
            if key_padding_mask.shape != (batch, seq_len):
                raise ValueError(
                    f"key_padding_mask must be {(batch, seq_len)}, got {tuple(key_padding_mask.shape)}"
                )
            # (B, L) -> (B, 1, 1, L): the same keys are hidden from every head and every query.
            # -inf becomes exactly 0 after softmax, so padding gets no weight at all.
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        # Dropout applies to the weights used for the output; the returned weights are the
        # distribution before dropout, which is what nn.MultiheadAttention reports.
        attended = F.dropout(weights, p=self.dropout, training=self.training) @ v  # (B, H, L, d)
        merged = attended.transpose(1, 2).reshape(batch, seq_len, self.embed_dim)
        return self.out_proj(merged), weights

    @torch.no_grad()
    def load_from_torch(self, ref: nn.MultiheadAttention) -> MultiHeadAttention:
        """Copy weights from an nn.MultiheadAttention so the two compute the same function.

        nn.MultiheadAttention stacks the q, k, v projections into one in_proj_weight of shape
        (3D, D), in that order, and one in_proj_bias of shape (3D,).
        """
        if ref.embed_dim != self.embed_dim or ref.num_heads != self.num_heads:
            raise ValueError("embed_dim / num_heads differ from the reference module")
        if not ref._qkv_same_embed_dim:
            raise ValueError("reference must use the fused in_proj_weight (kdim == vdim == embed_dim)")
        wq, wk, wv = ref.in_proj_weight.chunk(3, dim=0)
        for proj, w in zip((self.q_proj, self.k_proj, self.v_proj), (wq, wk, wv)):
            proj.weight.copy_(w)
        self.out_proj.weight.copy_(ref.out_proj.weight)
        if ref.in_proj_bias is not None:
            bq, bk, bv = ref.in_proj_bias.chunk(3, dim=0)
            for proj, b in zip((self.q_proj, self.k_proj, self.v_proj), (bq, bk, bv)):
                proj.bias.copy_(b)
            self.out_proj.bias.copy_(ref.out_proj.bias)
        return self
