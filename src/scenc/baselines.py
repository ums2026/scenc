"""Baselines for M6 (SPEC section 3: non-negotiable, without these the numbers mean nothing).

- PCA, 50 components, on log-normalized expression.
- HVG selection + logistic regression (the probe itself is the logistic regression, so this
  baseline supplies HVG-restricted log-normalized expression as the representation).
- Bag of genes: the mean of a gene embedding table over a cell's genes, no transformer at all
  (SPEC open question 4 - "worth checking by comparing against a bag-of-genes baseline").

Every fit uses the TRAINING SPLIT ONLY: PCA is fitted on train rows, HVGs are selected from
train rows, and both then transform all rows (CLAUDE.md rule 5). tests/test_baselines.py asserts
that val and test cells cannot change either.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA


def log_normalize(counts: sp.spmatrix, total_counts: np.ndarray, target_sum: float) -> np.ndarray:
    """log1p(counts / total * target_sum), dense (cells, genes) float32."""
    X = sp.csr_matrix(counts, dtype=np.float64)
    total = np.asarray(total_counts, dtype=np.float64)
    if np.any(total <= 0):
        raise ValueError("cells with zero total counts cannot be normalized")
    X.data *= np.repeat(target_sum / total, np.diff(X.indptr))
    return np.log1p(X.toarray()).astype(np.float32)


def pca_baseline(lognorm: np.ndarray, train_rows: np.ndarray, n_components: int = 50,
                 seed: int = 0) -> np.ndarray:
    """(n_cells, n_components); PCA fitted on training rows only."""
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(lognorm[train_rows])
    return pca.transform(lognorm).astype(np.float32)


def select_hvgs(lognorm: np.ndarray, train_rows: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Indices of the n_top most variable genes BY TRAINING CELLS ONLY (ties by gene index)."""
    var = lognorm[train_rows].var(axis=0)
    return np.sort(np.argsort(-var, kind="stable")[:n_top])


def hvg_baseline(lognorm: np.ndarray, train_rows: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Log-normalized expression restricted to training-selected HVGs."""
    return lognorm[:, select_hvgs(lognorm, train_rows, n_top)]


def bag_of_genes_baseline(gene_table: np.ndarray, token_rows: np.ndarray,
                          n_special: int) -> np.ndarray:
    """Mean of `gene_table` over each cell's gene tokens: the arm's embeddings with no transformer.

    gene_table: (vocab_size, d) the arm's gene embedding weights. token_rows: (n_cells, L) gene
    tokens, padded. SPEC open question 4: if this matches the trained encoder, both arms are
    mostly learning gene identity and the encoding barely matters.
    """
    out = np.zeros((len(token_rows), gene_table.shape[1]), dtype=np.float32)
    for i, row in enumerate(np.asarray(token_rows)):
        genes = row[row >= n_special]
        if genes.size:
            out[i] = gene_table[genes].mean(axis=0)
    return out
