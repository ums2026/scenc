import json

import numpy as np
import pytest

from scenc.splits import read_splits, stratified_split, write_splits

FRACS = {"train": 0.8, "val": 0.1, "test": 0.1}


def _cells():
    labels = ["T cell"] * 500 + ["B cell"] * 200 + ["macrophage"] * 37 + ["rare"] * 4 + ["solo"]
    ids = [f"cell{i}" for i in range(len(labels))]
    return ids, labels


def test_deterministic_for_seed_and_different_across_seeds():
    ids, labels = _cells()
    a = stratified_split(ids, labels, FRACS, seed=0)
    assert a == stratified_split(ids, labels, FRACS, seed=0)
    assert a != stratified_split(ids, labels, FRACS, seed=1)


def test_stratified_per_label():
    ids, labels = _cells()
    a = np.array(stratified_split(ids, labels, FRACS, seed=0))
    lab = np.array(labels)
    for name, n in [("T cell", 500), ("B cell", 200)]:
        sel = a[lab == name]
        assert (sel == "test").sum() == round(n * 0.1)
        assert (sel == "val").sum() == round(n * 0.1)
    # 37 cells: round(3.7) = 4 test, 4 val, 29 train
    sel = a[lab == "macrophage"]
    assert ((sel == "test").sum(), (sel == "val").sum()) == (4, 4)


def test_tiny_labels_go_to_train():
    ids, labels = _cells()
    a = np.array(stratified_split(ids, labels, FRACS, seed=0))
    lab = np.array(labels)
    assert set(a[lab == "solo"]) == {"train"}
    assert set(a[lab == "rare"]) == {"train"}  # round(0.4) = 0 for both val and test


def test_every_cell_assigned_once():
    ids, labels = _cells()
    a = stratified_split(ids, labels, FRACS, seed=3)
    assert len(a) == len(ids) and set(a) <= {"train", "val", "test"}


def test_rejects_bad_fractions_and_duplicate_ids():
    ids, labels = _cells()
    with pytest.raises(ValueError):
        stratified_split(ids, labels, {"train": 0.8, "val": 0.1, "test": 0.2}, seed=0)
    with pytest.raises(ValueError):
        stratified_split(ids[:-1] + ids[:1], labels, FRACS, seed=0)


def test_roundtrip_to_disk(tmp_path):
    ids, labels = _cells()
    a = stratified_split(ids, labels, FRACS, seed=0)
    meta = write_splits(tmp_path / "splits.tsv", ids, labels, a, {"seed": 0})
    assert read_splits(tmp_path / "splits.tsv") == dict(zip(ids, a))
    side = json.loads((tmp_path / "splits.json").read_text())
    assert side == meta and side["seed"] == 0 and sum(side["counts"].values()) == len(ids)
    assert side["train_only_labels"] == ["rare", "solo"]
