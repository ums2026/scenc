"""Tokenizers for both arms (M2). Tokenize once, save integer arrays, never re-tokenize per epoch.

Shared token dictionary: 0 <pad>, 1 <mask>, 2 <cls>, then one id per gene, in vocabulary order,
for the genes that have a training-split median. Both arms use the same ids.

For every cell both arms keep exactly the same genes (ADR 012):
    1. drop zeros and any excluded (probe held-out) genes;
    2. rank the rest by Geneformer's median-normalized expression, ties broken by token id;
    3. keep the top seq_len - 1 (one slot is <cls>).

Arm A (rank, Geneformer): [<cls>, g_1, g_2, ...] in that rank order. Position is the only
    carrier of magnitude; Arm A gets positional embeddings, Arm B does not (ADR 011).
Arm B (value, scGPT): the same genes sorted by token id (order is invisible to a model without
    positional embeddings, and sorting removes any accidental rank signal), each paired with an
    expression bin. Bins follow scGPT's preprocess.binning exactly: per cell, edges are the
    quantiles of that cell's nonzero values at linspace(0, 1, n_bins - 1), digitized with
    scGPT's random tie-spreading; values land in 1..n_bins-1. Binning uses ALL expressed genes
    of the cell, before truncation, as scGPT bins before it subsamples genes (ADR 013).

Note on invariance: scGPT bins log1p(normalize_total(x)). Within one cell both transforms are
strictly increasing, and quantile-bin assignment depends only on the order of the values, so
binning raw counts gives identical bins. Both arms are therefore invariant to multiplying a
cell's counts by a constant (tests/test_tokenize.py checks this).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

PAD, MASK, CLS = 0, 1, 2
SPECIAL_TOKENS = {"<pad>": PAD, "<mask>": MASK, "<cls>": CLS}
N_SPECIAL = len(SPECIAL_TOKENS)


@dataclass(frozen=True)
class TokenizerConfig:
    seq_len: int = 512  # including <cls>
    n_bins: int = 51  # scGPT default; bin 0 = no value (zero, <cls>, <pad>), 1..50 expressed
    target_sum: float = 10_000.0
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class GeneTokenDict:
    """Gene <-> token id. Genes are those with a training median, in vocabulary order."""

    def __init__(self, genes: list[str]):
        if len(genes) != len(set(genes)):
            raise ValueError("duplicate genes")
        self.genes = list(genes)
        self.token_of = {g: i + N_SPECIAL for i, g in enumerate(self.genes)}

    @classmethod
    def from_medians(cls, vocab: list[str], medians: dict[str, float]) -> GeneTokenDict:
        return cls([g for g in vocab if g in medians])

    def __len__(self) -> int:  # total vocabulary size including specials
        return N_SPECIAL + len(self.genes)

    def gene_of(self, token: int) -> str:
        if token < N_SPECIAL:
            raise ValueError(f"token {token} is a special token")
        return self.genes[token - N_SPECIAL]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"special": SPECIAL_TOKENS, "genes": self.genes}) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> GeneTokenDict:
        d = json.loads(Path(path).read_text())
        if d["special"] != SPECIAL_TOKENS:
            raise ValueError("special tokens in file differ from this code")
        return cls(d["genes"])


def scgpt_digitize(x: np.ndarray, edges: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """scGPT's _digitize(side="both"): values equal to several edges are spread uniformly at
    random over the bins those edges span. rng replaces scGPT's global np.random."""
    left = np.digitize(x, edges)
    right = np.digitize(x, edges, right=True)
    return np.ceil(rng.random(len(x)) * (right - left) + left).astype(np.int64)


def bin_cell(values: np.ndarray, n_bins: int, rng: np.random.Generator) -> np.ndarray:
    """Equal-proportion bins for one cell's nonzero values (scGPT preprocess.binning)."""
    if values.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.any(values <= 0):
        raise ValueError("bin_cell takes the nonzero values only")
    edges = np.quantile(values, np.linspace(0, 1, n_bins - 1))
    digits = scgpt_digitize(values, edges, rng)
    assert digits.min() >= 1 and digits.max() <= n_bins - 1
    return digits


def tokenize_cell(
    cols: np.ndarray,
    counts: np.ndarray,
    total_count: float,
    medians: np.ndarray,
    cfg: TokenizerConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tokenize one cell.

    cols: column indices (into the token dictionary's gene list) of this cell's nonzero,
        non-excluded genes. counts: their raw counts. total_count: the cell's total over ALL
        measured genes. medians: (n_genes,) training medians aligned with the gene list.
    Returns (arm_a_tokens, arm_b_genes, arm_b_values), each starting with <cls> and of the same
    length <= seq_len, unpadded.
    """
    cols = np.asarray(cols, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    keep_mask = counts > 0
    cols, counts = cols[keep_mask], counts[keep_mask]

    bins = bin_cell(counts, cfg.n_bins, rng)  # over every expressed gene, before truncation

    norm = counts / total_count * cfg.target_sum / medians[cols]
    order = np.lexsort((cols, -norm))  # primary: normalized value descending; tie: token id
    keep = order[: cfg.seq_len - 1]

    arm_a = np.concatenate([[CLS], cols[keep] + N_SPECIAL])
    by_id = keep[np.argsort(cols[keep], kind="stable")]
    arm_b_genes = np.concatenate([[CLS], cols[by_id] + N_SPECIAL])
    arm_b_values = np.concatenate([[0], bins[by_id]])
    return arm_a, arm_b_genes, arm_b_values


def tokenize_matrix(
    counts: sp.csr_matrix,
    total_counts: np.ndarray,
    medians: np.ndarray,
    cfg: TokenizerConfig,
    out_dir: str | Path | None = None,
    exclude: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Tokenize every row of `counts` (n_cells, n_genes), columns aligned with the token
    dictionary. `exclude` is an optional (n_genes,) bool mask of genes removed from every input
    (probe 2's held-out genes) before binning and ranking.

    Returns padded arrays arm_a_tokens, arm_b_genes (int32) and arm_b_values (int16), each
    (n_cells, seq_len), plus lengths (n_cells,) counting <cls>. If out_dir is given they are
    written there as .npy memory maps, so memory stays bounded for large corpora.

    Cell i's binning RNG is seeded by (cfg.seed, i), so results do not depend on processing order.
    """
    counts = sp.csr_matrix(counts)
    n, g = counts.shape
    if medians.shape != (g,):
        raise ValueError("medians must have one entry per column")
    if exclude is not None and exclude.shape != (g,):
        raise ValueError("exclude must have one entry per column")

    shapes = {"arm_a_tokens": np.int32, "arm_b_genes": np.int32, "arm_b_values": np.int16}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays = {
            k: np.lib.format.open_memmap(out_dir / f"{k}.npy", mode="w+", dtype=dt,
                                         shape=(n, cfg.seq_len))
            for k, dt in shapes.items()
        }
    else:
        arrays = {k: np.zeros((n, cfg.seq_len), dtype=dt) for k, dt in shapes.items()}
    for a in arrays.values():
        a[:] = PAD
    lengths = np.zeros(n, dtype=np.int32)

    for i in range(n):
        lo, hi = counts.indptr[i], counts.indptr[i + 1]
        cols, vals = counts.indices[lo:hi], counts.data[lo:hi]
        if exclude is not None:
            keep = ~exclude[cols]
            cols, vals = cols[keep], vals[keep]
        rng = np.random.default_rng([cfg.seed, i])
        a, bg, bv = tokenize_cell(cols, vals, total_counts[i], medians, cfg, rng)
        k = len(a)
        arrays["arm_a_tokens"][i, :k] = a
        arrays["arm_b_genes"][i, :k] = bg
        arrays["arm_b_values"][i, :k] = bv
        lengths[i] = k

    arrays["lengths"] = lengths
    if out_dir is not None:
        np.save(out_dir / "lengths.npy", lengths)
        for k in shapes:
            arrays[k].flush()
    return arrays


def decode_arm_a(row: np.ndarray, tokens: GeneTokenDict) -> list[str]:
    """Genes of one Arm A row, in rank order (specials and padding dropped)."""
    return [tokens.gene_of(int(t)) for t in row if t >= N_SPECIAL]


def decode_arm_b(genes: np.ndarray, values: np.ndarray, tokens: GeneTokenDict) -> dict[str, int]:
    """{gene: bin} for one Arm B row (specials and padding dropped)."""
    return {tokens.gene_of(int(t)): int(v) for t, v in zip(genes, values) if t >= N_SPECIAL}
