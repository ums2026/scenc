"""Gene median dictionary for rank value encoding (Arm A), from the TRAINING SPLIT ONLY.

Following Geneformer: each cell's counts are divided by that cell's total counts and scaled to
`target_sum`; a gene's median is the median of its *nonzero* normalized values across cells.
Arm A later divides each cell's normalized expression by these medians before ranking.

Leakage guard (CLAUDE.md rule 5): the public entry point takes the full matrix plus the split
assignment and drops every non-train row *before* any statistic is computed, so val/test cells
cannot influence the result. tests/test_medians.py asserts this.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def nonzero_medians(
    counts: sp.spmatrix | np.ndarray,
    total_counts: np.ndarray,
    target_sum: float,
) -> np.ndarray:
    """Per-gene median of nonzero depth-normalized values over all rows given.

    counts: (n_cells, n_genes) raw counts. total_counts: (n_cells,) per-cell totals used for
    normalization; these are totals over *all* genes measured, not just the vocabulary columns,
    so restricting the vocabulary does not change a cell's depth. Returns (n_genes,) float64,
    NaN where a gene is zero in every row.
    """
    total_counts = np.asarray(total_counts, dtype=np.float64)
    if counts.shape[0] != total_counts.shape[0]:
        raise ValueError("counts and total_counts disagree on number of cells")
    if np.any(total_counts <= 0):
        raise ValueError("cells with zero total counts cannot be depth-normalized")
    X = sp.csr_matrix(counts, dtype=np.float64)
    X.eliminate_zeros()
    # Scale each row by target_sum / total: CSR stores rows contiguously.
    X.data *= np.repeat(target_sum / total_counts, np.diff(X.indptr))
    X = X.tocsc()
    out = np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        col = X.data[X.indptr[j] : X.indptr[j + 1]]
        if col.size:
            out[j] = np.median(col)
    return out


def gene_medians_from_split(
    counts: sp.spmatrix | np.ndarray,
    total_counts: np.ndarray,
    gene_ids: list[str],
    split: list[str] | np.ndarray,
    target_sum: float,
) -> dict[str, float]:
    """Gene medians computed from rows whose split is 'train'; all other rows are discarded first.

    Returns {gene_id: median} for genes with at least one nonzero training value. Genes with no
    nonzero training value are omitted (they cannot be median-normalized, so Arm A cannot rank
    them; Geneformer drops such genes the same way).
    """
    split = np.asarray(split)
    if split.shape[0] != counts.shape[0]:
        raise ValueError("split and counts disagree on number of cells")
    if len(gene_ids) != counts.shape[1]:
        raise ValueError("gene_ids and counts disagree on number of genes")
    train = np.flatnonzero(split == "train")
    if train.size == 0:
        raise ValueError("no training cells")
    med = nonzero_medians(counts[train], np.asarray(total_counts)[train], target_sum)
    return {g: float(m) for g, m in zip(gene_ids, med) if not np.isnan(m)}


def write_medians(medians: dict[str, float], path: str | Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "medians": medians}, indent=1, sort_keys=True) + "\n")


def read_medians(path: str | Path) -> dict[str, float]:
    return json.loads(Path(path).read_text())["medians"]
