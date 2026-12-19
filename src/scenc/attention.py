"""Hand-written multi-head self-attention (M1). THE FORWARD PASS IS RESERVED FOR THE OWNER.

SPEC.md section 4 and CLAUDE.md rule 4: implement this by hand, with no nn.MultiheadAttention,
no nn.TransformerEncoder and no F.scaled_dot_product_attention, then prove it matches
nn.MultiheadAttention with tests/test_attention.py. Only after that passes may the long runs swap
in the optimized PyTorch kernel.

What is scaffolded here: the constructor and the parameter layout. The layout is fixed because
the equivalence test copies nn.MultiheadAttention's weights into these four nn.Linear layers
(see `load_from_torch`). What is left: `forward`.
"""

from __future__ import annotations

import torch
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
        """
        raise NotImplementedError(
            "M1 is reserved for the owner (CLAUDE.md rule 4). Implement multi-head attention here, "
            "then run: pytest tests/test_attention.py"
        )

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
