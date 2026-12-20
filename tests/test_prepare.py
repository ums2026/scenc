"""End-to-end M0b pipeline on a synthetic h5ad, with no network access."""

import gzip
import json
import zipfile

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scenc import prepare
from scenc.medians import read_medians
from scenc.splits import read_splits
from scenc.tokenizer import GeneTokenDict, decode_arm_a, decode_arm_b
from scenc.vocab import GENES_MEMBER

PC = [f"ENSG{i:011d}" for i in range(6)]
OTHER = ["ENSG00000999998", "ENSG00000999999"]  # in the data, not protein-coding


def _setup(tmp_path, raw_in_raw=True):
    data_dir = tmp_path / "data"
    wheel = data_dir / "reference" / "ref.whl"
    wheel.parent.mkdir(parents=True)
    rows = [f"{g},G{i},1,100,protein_coding" for i, g in enumerate(PC)]
    rows.append("ENSG00000777777,NOTINDATA,1,100,protein_coding")
    rows += [f"{g},X,1,100,lncRNA" for g in OTHER]
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(GENES_MEMBER, gzip.compress(("\n".join(rows) + "\n").encode()))

    rng = np.random.default_rng(0)
    n = 300
    counts = rng.poisson(2.0, size=(n, len(PC) + len(OTHER))).astype(np.float32)
    var = pd.DataFrame(index=PC + OTHER)
    obs = pd.DataFrame(
        {"cell_type": rng.choice(["a", "b", "c"], size=n),
         "assay": ["10x 3' v3"] * (n - 20) + ["Smart-seq2"] * 20},
        index=[f"c{i}" for i in range(n)],
    )
    if raw_in_raw:
        ad = anndata.AnnData(X=sp.csr_matrix(np.log1p(counts)), obs=obs, var=var)
        ad.raw = anndata.AnnData(X=sp.csr_matrix(counts), obs=obs, var=var)
    else:
        ad = anndata.AnnData(X=sp.csr_matrix(counts), obs=obs, var=var)
    (data_dir / "raw").mkdir()
    ad.write_h5ad(data_dir / "raw" / "toy.h5ad")

    cfg = {
        "seed": 0,
        "data_dir": str(data_dir),
        "label_key": "cell_type",
        "split_fractions": {"train": 0.8, "val": 0.1, "test": 0.1},
        "target_sum": 10000,
        "tokenizer": {"seq_len": 4, "n_bins": 11},
        "gene_reference": {"url": "https://example.invalid/ref.whl", "sha256": None,
                           "member": GENES_MEMBER},
        "dataset": {"name": "toy", "census_release": "x", "dataset_id": "toy"},
    }
    return cfg, counts, obs


@pytest.mark.parametrize("raw_in_raw", [True, False])
def test_end_to_end(tmp_path, raw_in_raw):
    cfg, counts, obs = _setup(tmp_path, raw_in_raw)
    report = prepare.run(cfg)
    d = tmp_path / "data"

    assert report["vocab_size"] == len(PC) + 1  # includes the vocab gene absent from this dataset
    assert report["n_cells"] == 300

    splits = read_splits(d / "toy" / "splits" / "splits.tsv")
    assert list(splits) == list(obs.index)

    medians = read_medians(d / "toy" / "gene_medians.json")
    assert set(medians) == set(PC)  # non-protein-coding and absent genes have no median
    # Recompute by hand from train cells only; depth is over ALL genes, including non-vocab.
    train = np.array([splits[c] == "train" for c in obs.index])
    total = counts.sum(axis=1)
    norm = counts[train, : len(PC)] / total[train, None] * 10000
    for j, g in enumerate(PC):
        col = norm[:, j]
        assert medians[g] == pytest.approx(float(np.median(col[col > 0])))

    # A second run reuses everything on disk and reports the same thing.
    assert prepare.run(cfg) == {k: v for k, v in report.items() if k != "splits"}


def test_assay_filter_applied_before_split_and_medians(tmp_path):
    cfg, counts, obs = _setup(tmp_path)
    cfg["dataset"]["assays"] = ["10x 3' v3"]
    report = prepare.run(cfg)
    assert (report["n_cells_in_file"], report["n_cells"]) == (300, 280)
    splits = read_splits(tmp_path / "data" / "toy" / "splits" / "splits.tsv")
    keep = (obs["assay"] == "10x 3' v3").to_numpy()
    assert list(splits) == list(obs.index[keep])  # Smart-seq2 cells never enter the splits

    medians = read_medians(tmp_path / "data" / "toy" / "gene_medians.json")
    train = np.array([splits.get(c) == "train" for c in obs.index])
    total = counts.sum(axis=1)
    col = counts[train, 0] / total[train] * 10000
    assert medians[PC[0]] == pytest.approx(float(np.median(col[col > 0])))


def test_unknown_assay_is_an_error(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    cfg["dataset"]["assays"] = ["10x 5' v2"]
    with pytest.raises(ValueError, match="assays not present"):
        prepare.run(cfg)


def test_stale_medians_are_refused(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    prepare.run(cfg)
    split_path = tmp_path / "data" / "toy" / "splits" / "splits.tsv"
    split_path.write_text(split_path.read_text().replace("\ttrain", "\tval", 1))
    with pytest.raises(RuntimeError, match="different split file"):
        prepare.run(cfg)


def test_non_integer_counts_rejected():
    ad = anndata.AnnData(X=sp.csr_matrix(np.array([[0.5, 1.0]])))
    with pytest.raises(ValueError, match="raw integer counts"):
        prepare.raw_counts(ad)


def test_report_written(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    prepare.run(cfg)
    rep = json.loads((tmp_path / "data" / "toy" / "prepare_report.json").read_text())
    assert rep["genes_with_median"] == len(PC)


def test_tokens_written_for_both_arms(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    report = prepare.run(cfg)
    tokdir = tmp_path / "data" / "toy" / "tokens"
    td = GeneTokenDict.load(tokdir / "token_dictionary.json")
    assert td.genes == PC  # genes with a training median, in vocabulary order
    a = np.load(tokdir / "arm_a_tokens.npy")
    bg, bv = np.load(tokdir / "arm_b_genes.npy"), np.load(tokdir / "arm_b_values.npy")
    assert a.shape == bg.shape == bv.shape == (300, 4)
    for i in range(300):
        assert set(decode_arm_a(a[i], td)) == set(decode_arm_b(bg[i], bv[i], td))
    assert report["tokens"]["n_cells"] == 300
    assert report["tokens"]["frac_cells_truncated"] > 0.9  # 6 genes, room for 3
    # ADR 021: pretraining keeps probe 2's held-out genes; only the probe re-tokenizes without
    # them. If this ever becomes non-empty, the token arrays must be rebuilt before M4.
    meta = json.loads((tokdir / "tokens_meta.json").read_text())
    assert meta["excluded_genes"] == []


def test_stale_tokens_are_refused(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    prepare.run(cfg)
    cfg["tokenizer"]["n_bins"] = 21
    with pytest.raises(RuntimeError, match="different medians or tokenizer settings"):
        prepare.run(cfg)
