"""Masking for pretraining (M3). Both arms mask the SAME genes of a cell at a given step.

For cell c at step s, an RNG seeded by (seed, s, c) picks k = max(1, round(rate * n)) of the
cell's n genes, choosing among them in token-id order, which both arms can reconstruct from their
own rows. So Arm A and Arm B, trained in separate runs, mask identical genes (ADR 016).

Arm A (masked gene identity, Geneformer via BERT's collator): of the chosen positions, 80% become
    <mask>, 10% a random gene token, 10% stay unchanged; the label is the original token.
Arm B (masked value, scGPT): the chosen positions keep their gene id, their value becomes the
    <mask> value; the label is the original bin.
Labels are -100 (ignored by cross-entropy) everywhere else, including <cls> and padding.
"""

from __future__ import annotations

import numpy as np

from scenc.tokenizer import MASK, N_SPECIAL

IGNORE = -100


def _chosen_genes(gene_ids: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """gene_ids: this cell's gene tokens (no specials) in any order. Returns the chosen ones."""
    canonical = np.sort(gene_ids)
    if canonical.size == 0:
        return canonical
    k = max(1, int(np.floor(rate * canonical.size + 0.5)))
    return canonical[rng.permutation(canonical.size)[:k]]


def _rng(seed: int, step: int, cell: int) -> np.random.Generator:
    return np.random.default_rng([seed, step, cell])


def mask_arm_a(tokens: np.ndarray, cells: np.ndarray, step: int, rate: float, seed: int,
               vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """tokens (B, L) Arm A rows for the cells with ids `cells` (B,). Returns (inputs, labels)."""
    inputs = tokens.copy()
    labels = np.full_like(tokens, IGNORE)
    for r, cell in enumerate(cells):
        row = tokens[r]
        is_gene = row >= N_SPECIAL
        rng = _rng(seed, step, int(cell))
        chosen = _chosen_genes(row[is_gene], rate, rng)
        pos = np.flatnonzero(is_gene & np.isin(row, chosen))
        labels[r, pos] = row[pos]
        u = rng.random(pos.size)
        inputs[r, pos[u < 0.8]] = MASK
        rand_pos = pos[(u >= 0.8) & (u < 0.9)]
        inputs[r, rand_pos] = rng.integers(N_SPECIAL, vocab_size, size=rand_pos.size)
    return inputs, labels


def mask_arm_b(genes: np.ndarray, values: np.ndarray, cells: np.ndarray, step: int, rate: float,
               seed: int, mask_value: int) -> tuple[np.ndarray, np.ndarray]:
    """genes, values (B, L) Arm B rows. Returns (input values, labels); genes are not changed."""
    inputs = values.copy()
    labels = np.full_like(values, IGNORE)
    for r, cell in enumerate(cells):
        row = genes[r]
        is_gene = row >= N_SPECIAL
        chosen = _chosen_genes(row[is_gene], rate, _rng(seed, step, int(cell)))
        pos = np.flatnonzero(is_gene & np.isin(row, chosen))
        labels[r, pos] = values[r, pos]
        inputs[r, pos] = mask_value
    return inputs, labels


def masked_genes(tokens_or_genes: np.ndarray, labels: np.ndarray, values_masked: bool) -> list[set]:
    """Per row, the set of gene tokens that carry a label (helper for tests and checks)."""
    out = []
    for row, lab in zip(tokens_or_genes, labels):
        sel = lab != IGNORE
        out.append(set((lab[sel] if not values_masked else row[sel]).tolist()))
    return out

