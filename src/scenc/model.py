"""The two arms (M3): arm-specific input layer and pretraining head around the shared Trunk.

Arm A (rank, Geneformer): gene embedding + learned absolute position embedding (ADR 011);
    head weight-tied to the gene embedding table, no bias, so it adds no parameters (SPEC 3).
Arm B (value, scGPT): gene embedding + expression-bin embedding, no positions (ADR 011);
    head Linear(D, n_bins) without bias, predicting the masked bin (SPEC 3).

Both arms: the summed embeddings pass through LayerNorm and dropout before the trunk, and every
gene id shares one token dictionary (ADR 012). See docs/decisions/015-input-layers-and-heads.md.
"""

from __future__ import annotations

import torch
from torch import nn

from scenc.attention import MultiHeadAttention
from scenc.tokenizer import PAD
from scenc.trunk import Trunk, TrunkConfig

EMB_INIT_STD = 0.02  # BERT/Geneformer initializer_range; nn.Embedding's default N(0, 1) is far too
# large for Arm A, whose head reuses the gene table: initial logits would have std ~16.


def _init_embedding(emb: nn.Embedding) -> nn.Embedding:
    nn.init.normal_(emb.weight, std=EMB_INIT_STD)
    if emb.padding_idx is not None:
        with torch.no_grad():
            emb.weight[emb.padding_idx].zero_()
    return emb


class ArmA(nn.Module):
    arm = "A"

    def __init__(self, vocab_size: int, seq_len: int, trunk: TrunkConfig,
                 attention_cls: type[nn.Module] = MultiHeadAttention):
        super().__init__()
        d = trunk.d_model
        self.gene_emb = _init_embedding(nn.Embedding(vocab_size, d, padding_idx=PAD))
        self.pos_emb = _init_embedding(nn.Embedding(seq_len, d))
        self.emb_norm = nn.LayerNorm(d)
        self.emb_drop = nn.Dropout(trunk.dropout)
        self.trunk = Trunk(trunk, attention_cls)

    def encode(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens (B, L) -> hidden (B, L, D), padding mask (B, L) with True = padding."""
        pad = tokens == PAD
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.emb_drop(self.emb_norm(self.gene_emb(tokens) + self.pos_emb(pos)))
        return self.trunk(x, key_padding_mask=pad), pad

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """(N, D) -> (N, vocab_size) logits over gene identity, tied to the input table."""
        return h @ self.gene_emb.weight.T


class ArmB(nn.Module):
    arm = "B"

    def __init__(self, vocab_size: int, n_bins: int, trunk: TrunkConfig,
                 attention_cls: type[nn.Module] = MultiHeadAttention):
        super().__init__()
        d = trunk.d_model
        self.n_bins = n_bins
        self.mask_value = n_bins  # value index n_bins is the <mask> value
        self.gene_emb = _init_embedding(nn.Embedding(vocab_size, d, padding_idx=PAD))
        self.value_emb = _init_embedding(nn.Embedding(n_bins + 1, d))
        self.emb_norm = nn.LayerNorm(d)
        self.emb_drop = nn.Dropout(trunk.dropout)
        self.trunk = Trunk(trunk, attention_cls)
        self.value_head = nn.Linear(d, n_bins, bias=False)

    def encode(self, genes: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """genes, values (B, L) -> hidden (B, L, D), padding mask (B, L) with True = padding."""
        pad = genes == PAD
        x = self.emb_drop(self.emb_norm(self.gene_emb(genes) + self.value_emb(values)))
        return self.trunk(x, key_padding_mask=pad), pad

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """(N, D) -> (N, n_bins) logits over expression bins."""
        return self.value_head(h)


def build_model(arm: str, vocab_size: int, seq_len: int, n_bins: int, trunk: TrunkConfig,
                attention_cls: type[nn.Module] = MultiHeadAttention) -> nn.Module:
    if arm == "A":
        return ArmA(vocab_size, seq_len, trunk, attention_cls)
    if arm == "B":
        return ArmB(vocab_size, n_bins, trunk, attention_cls)
    raise ValueError(f"arm must be 'A' or 'B', got {arm!r}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total and trunk parameter counts (SPEC 3: report both arms' counts, do not equalize)."""
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trunk": sum(p.numel() for p in model.trunk.parameters()),
    }
