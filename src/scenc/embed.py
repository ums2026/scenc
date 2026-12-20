"""Frozen-encoder cell embeddings for the probes (M6).

SPEC section 3: the probes compare arms through a frozen encoder with a linear head only. This
module turns a pretrained checkpoint into one vector per cell and nothing else: no fine-tuning,
no gradients, identical procedure for both arms (ADR 019).

Row i of the returned matrix is cell i of the token arrays, which is cell i of the split file.
Sequences are NOT bucketed by length, so the original cell order is preserved by construction;
SPEC section 8 warns that adding bucketing later would require restoring it, and
tests/test_embed.py asserts the order either way.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scenc.tokenizer import N_SPECIAL, PAD
from scenc.train import TokenData

POOLINGS = ("mean", "cls")


@torch.no_grad()
def embed_cells(model: nn.Module, data: TokenData, batch_size: int = 64, pooling: str = "mean",
                device: str = "cpu") -> np.ndarray:
    """(n_cells, d_model) float32 embeddings from a frozen model.

    pooling "mean": average of the gene tokens' final hidden states, padding and <cls> excluded
        (Geneformer's cell embedding). "cls": the <cls> position's final hidden state (scGPT's).
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
    model.to(device).eval()
    out = np.zeros((len(data), model.trunk.config.d_model), dtype=np.float32)
    for start in range(0, len(data), batch_size):
        rows = slice(start, min(start + batch_size, len(data)))
        if model.arm == "A":
            tokens = torch.from_numpy(np.asarray(data.arm_a_tokens[rows]).astype(np.int64))
            h, _ = model.encode(tokens.to(device))
            ids = tokens
        else:
            genes = torch.from_numpy(np.asarray(data.arm_b_genes[rows]).astype(np.int64))
            values = torch.from_numpy(np.asarray(data.arm_b_values[rows]).astype(np.int64))
            h, _ = model.encode(genes.to(device), values.to(device))
            ids = genes
        if pooling == "cls":
            pooled = h[:, 0]
        else:
            is_gene = (ids >= N_SPECIAL).to(device=h.device, dtype=h.dtype).unsqueeze(-1)
            pooled = (h * is_gene).sum(1) / is_gene.sum(1).clamp(min=1)
        out[rows] = pooled.float().cpu().numpy()
    return out


def load_checkpoint_model(path, arm: str, vocab_size: int, seq_len: int, n_bins: int, trunk,
                          attention_cls=None, device: str = "cpu") -> nn.Module:
    """Rebuild an arm and load its pretrained weights from a training checkpoint."""
    from scenc.model import build_model

    kwargs = {} if attention_cls is None else {"attention_cls": attention_cls}
    model = build_model(arm, vocab_size, seq_len, n_bins, trunk, **kwargs)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["payload"]["model"] if "payload" in state else state)
    return model


def assert_padding_excluded(data: TokenData) -> None:
    """Guard: every row must start with a non-pad token, or mean pooling would divide by zero."""
    first = np.asarray(data.arm_a_tokens[:, 0])
    if np.any(first == PAD):
        raise ValueError("some rows are entirely padding")
