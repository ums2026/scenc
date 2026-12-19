"""Cell-level train/val/test splits, stratified by cell type, from a fixed seed.

Pretraining, gene medians and every probe use these same boundaries (SPEC.md section 5).
See docs/decisions/005-split-fractions-and-rare-cell-types.md for the fractions and for what
happens to cell types too small to split.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def stratified_split(
    cell_ids: list[str],
    labels: list[str],
    fractions: dict[str, float],
    seed: int,
) -> list[str]:
    """Assign each cell to 'train', 'val' or 'test', stratified by label.

    Within each label (visited in sorted order, so the result does not depend on dict ordering),
    cells are permuted by a single seeded generator, then the first round(n * f_test) go to test,
    the next round(n * f_val) to val, and the rest to train. A label too small for a cell to round
    into val or test goes entirely to train. The assignment depends only on (cell_ids order,
    labels, fractions, seed).
    """
    if set(fractions) != set(SPLITS):
        raise ValueError(f"fractions must have keys {SPLITS}, got {sorted(fractions)}")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    if len(cell_ids) != len(labels):
        raise ValueError("cell_ids and labels differ in length")
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError("cell_ids are not unique")

    labels_arr = np.asarray(labels, dtype=object)
    out = np.empty(len(cell_ids), dtype=object)
    rng = np.random.default_rng(seed)
    for lab in sorted(set(labels)):
        idx = np.flatnonzero(labels_arr == lab)
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_test = _round_half_up(n * fractions["test"])
        n_val = _round_half_up(n * fractions["val"])
        if n_test + n_val >= n:  # always leave at least one cell of every label in train
            n_test, n_val = 0, 0
        out[idx[:n_test]] = "test"
        out[idx[n_test : n_test + n_val]] = "val"
        out[idx[n_test + n_val :]] = "train"
    return out.tolist()


def write_splits(
    path: str | Path,
    cell_ids: list[str],
    labels: list[str],
    assignment: list[str],
    meta: dict,
) -> dict:
    """Write splits as a TSV (cell_id, label, split) plus a JSON sidecar with counts and sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["cell_id", "label", "split"])
        w.writerows(zip(cell_ids, labels, assignment))
    counts = {s: int(sum(a == s for a in assignment)) for s in SPLITS}
    sidecar = {
        **meta,
        "n_cells": len(cell_ids),
        "counts": counts,
        "train_only_labels": sorted(
            {lab for lab, a in zip(labels, assignment)}
            - {lab for lab, a in zip(labels, assignment) if a != "train"}
        ),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar


def read_splits(path: str | Path) -> dict[str, str]:
    """Return {cell_id: split}."""
    with open(path, newline="") as f:
        return {r["cell_id"]: r["split"] for r in csv.DictReader(f, delimiter="\t")}
