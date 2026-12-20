"""Linear probes on frozen representations (M6). Identical for every representation compared.

A "representation" here is any (n_cells, k) matrix: an arm's frozen embeddings, PCA components,
or a baseline's features. Every probe fits on the training split only, tunes its one
regularization parameter on val, and reports the test score (ADR 020), so nothing about val or
test touches the fitted model.

Probe 1 - cell-type classification, macro-F1 (SPEC: general representation quality).
Probe 2 - magnitude recovery on held-out genes, mean per-gene Pearson r and R^2. A manipulation
    check (SPEC section 3), not the headline. The held-out genes are absent from the probe's
    input but were present during pretraining (ADR 021), so this asks whether magnitude survives
    in the cell embedding, NOT whether the encoder extrapolates to unseen genes. The M7 write-up
    must state it that way.
Probe 2b - total counts, reported as SECONDARY ONLY: library size correlates with the number of
    detected genes, which both arms see as sequence length.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import StandardScaler

C_GRID = (0.01, 0.1, 1.0, 10.0)
ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0)
# sklearn 1.10 renamed LogisticRegression's C to alpha = 1 / C; support both so the probe runs
# unchanged on Colab's sklearn and on newer versions.
_LOGREG_USES_ALPHA = "alpha" in LogisticRegression().get_params()


def _logreg(C: float, seed: int) -> LogisticRegression:
    kw = {"alpha": 1.0 / C} if _LOGREG_USES_ALPHA else {"C": C}
    return LogisticRegression(max_iter=2000, random_state=seed, **kw)


def split_masks(splits: list[str] | np.ndarray) -> dict[str, np.ndarray]:
    s = np.asarray(splits)
    return {name: np.flatnonzero(s == name) for name in ("train", "val", "test")}


def _scaled(X: np.ndarray, idx: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Standardize features using the TRAINING rows only."""
    scaler = StandardScaler().fit(X[idx["train"]])
    return {k: scaler.transform(X[v]) for k, v in idx.items()}


def cell_type_probe(X: np.ndarray, labels: list[str] | np.ndarray, splits, seed: int = 0) -> dict:
    """Multinomial logistic regression; C chosen on val; macro-F1 on test."""
    idx = split_masks(splits)
    y = np.asarray(labels)
    Z = _scaled(X, idx)
    best = None
    for C in C_GRID:
        clf = _logreg(C, seed)
        clf.fit(Z["train"], y[idx["train"]])
        val = f1_score(y[idx["val"]], clf.predict(Z["val"]), average="macro")
        if best is None or val > best["val_macro_f1"]:
            best = {"C": C, "val_macro_f1": float(val), "clf": clf}
    clf = best.pop("clf")
    pred = clf.predict(Z["test"])
    return {
        **best,
        "test_macro_f1": float(f1_score(y[idx["test"]], pred, average="macro")),
        "test_accuracy": float((pred == y[idx["test"]]).mean()),
        "n_classes_test": len(set(y[idx["test"]].tolist())),
    }


def _nan_safe(fn, r: np.ndarray) -> float:
    """nanmean/nanmedian without the All-NaN warning when every gene was constant."""
    return float("nan") if np.all(np.isnan(r)) else float(fn(r))


def _per_gene_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Pearson r per column; NaN where a column is constant in either array."""
    y_true = np.asarray(y_true).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred).reshape(len(y_pred), -1)
    out = np.full(y_true.shape[1], np.nan)
    for j in range(y_true.shape[1]):
        a, b = y_true[:, j], y_pred[:, j]
        if a.std() > 0 and b.std() > 0:
            out[j] = np.corrcoef(a, b)[0, 1]
    return out


def magnitude_probe(X: np.ndarray, targets: np.ndarray, splits, seed: int = 0) -> dict:
    """Multi-output ridge from the representation to held-out gene expression.

    targets: (n_cells, n_held_out) log1p of depth-normalized counts. alpha chosen on val by mean
    per-gene Pearson r; test scores reported per gene and averaged.
    """
    idx = split_masks(splits)
    targets = np.asarray(targets).reshape(len(targets), -1)
    Z = _scaled(X, idx)
    best = None
    for alpha in ALPHA_GRID:
        reg = Ridge(alpha=alpha, random_state=seed)
        reg.fit(Z["train"], targets[idx["train"]])
        val = _nan_safe(np.nanmean, _per_gene_pearson(targets[idx["val"]], reg.predict(Z["val"])))
        if best is None or val > best["val_mean_pearson"]:
            best = {"alpha": alpha, "val_mean_pearson": val, "reg": reg}
    reg = best.pop("reg")
    pred = np.asarray(reg.predict(Z["test"])).reshape(len(idx["test"]), -1)
    r = _per_gene_pearson(targets[idx["test"]], pred)
    return {
        **best,
        "test_mean_pearson": _nan_safe(np.nanmean, r),
        "test_median_pearson": _nan_safe(np.nanmedian, r),
        "test_mean_r2": float(np.mean([
            r2_score(targets[idx["test"]][:, j], pred[:, j])
            for j in range(targets.shape[1])
        ])),
        "n_genes": int(targets.shape[1]),
    }


def total_counts_probe(X: np.ndarray, total_counts: np.ndarray, splits, seed: int = 0) -> dict:
    """SECONDARY ONLY (SPEC section 3): predicts log total counts; library size tracks the
    number of detected genes, which both arms see as sequence length."""
    y = np.log1p(np.asarray(total_counts, dtype=np.float64))
    res = magnitude_probe(X, y[:, None], splits, seed)
    return {"alpha": res["alpha"], "test_pearson": res["test_mean_pearson"],
            "test_r2": res["test_mean_r2"], "secondary": True}


def run_probes(X: np.ndarray, labels, splits, magnitude_targets: np.ndarray | None,
               total_counts: np.ndarray | None, seed: int = 0) -> dict:
    """Every probe for one representation. Shapes must match row for row."""
    for name, arr in (("labels", labels), ("magnitude_targets", magnitude_targets),
                      ("total_counts", total_counts)):
        if arr is not None and len(arr) != len(X):
            raise ValueError(f"{name} has {len(arr)} rows, representation has {len(X)}")
    out = {"cell_type": cell_type_probe(X, labels, splits, seed)}
    if magnitude_targets is not None:
        out["magnitude"] = magnitude_probe(X, magnitude_targets, splits, seed)
    if total_counts is not None:
        out["total_counts"] = total_counts_probe(X, total_counts, splits, seed)
    return out
