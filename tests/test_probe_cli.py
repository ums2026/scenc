"""End-to-end M6 run on a synthetic dataset, including the held-out gene machinery."""

import json

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from scenc import probe
from scenc.model import build_model
from scenc.splits import write_splits
from scenc.tokenizer import GeneTokenDict, TokenizerConfig, tokenize_matrix
from scenc.trunk import TrunkConfig

N_GENES, N_CELLS = 60, 200
TRUNK = {"n_layers": 2, "d_model": 16, "n_heads": 4, "d_ff": 32}


def _workspace(tmp_path, with_checkpoint=False, torch_attention=None):
    data_dir = tmp_path / "data"
    tissue = data_dir / "toy"
    rng = np.random.default_rng(0)
    # Three cell types with different expression profiles, so the probes have real signal.
    types = rng.integers(0, 3, N_CELLS)
    base_rate = rng.uniform(0.5, 4.0, (3, N_GENES))
    dense = rng.poisson(base_rate[types])
    total = dense.sum(1).astype(float)
    genes = [f"ENSG{i:011d}" for i in range(N_GENES)]
    cell_ids = [f"c{i}" for i in range(N_CELLS)]

    var = pd.DataFrame(index=genes)
    obs = pd.DataFrame({"cell_type": [f"t{t}" for t in types],
                        "assay": ["10x 3' v3"] * N_CELLS}, index=cell_ids)
    ad = anndata.AnnData(X=sp.csr_matrix(dense.astype(np.float32)), obs=obs, var=var)
    (data_dir / "raw").mkdir(parents=True)
    ad.write_h5ad(data_dir / "raw" / "toy.h5ad")

    medians = {g: 1.0 for g in genes}
    (tissue).mkdir(parents=True, exist_ok=True)
    (tissue / "gene_medians.json").write_text(json.dumps({"meta": {}, "medians": medians}))
    tcfg = TokenizerConfig(seq_len=24, n_bins=11)
    tokenize_matrix(sp.csr_matrix(dense), total, np.ones(N_GENES), tcfg,
                    out_dir=tissue / "tokens")
    GeneTokenDict(genes).save(tissue / "tokens" / "token_dictionary.json")
    (tissue / "tokens" / "tokens_meta.json").write_text(json.dumps({"tokenizer": tcfg.to_dict()}))
    write_splits(tissue / "splits" / "splits.tsv", cell_ids, [f"t{t}" for t in types],
                 ["train"] * 120 + ["val"] * 40 + ["test"] * 40, {})

    data_cfg = tmp_path / "data.json"
    data_cfg.write_text(json.dumps({
        "seed": 0, "data_dir": str(data_dir), "label_key": "cell_type", "target_sum": 10000,
        "dataset": {"name": "toy", "dataset_id": "toy", "assays": ["10x 3' v3"]}}))

    cfg = {
        "data_config": str(data_cfg), "out_dir": str(tmp_path / "runs"), "trunk": TRUNK,
        "pooling": "mean", "pca_components": 10, "n_hvg": 20, "batch_size": 32,
        "held_out_genes": {"n_genes": 5, "min_detected_frac": 0.05, "max_detected_frac": 0.95,
                           "seed": 0},
        "checkpoints": {},
    }
    if with_checkpoint:
        torch.manual_seed(0)
        m = build_model("A", N_GENES + 3, 24, 11, TrunkConfig(**TRUNK),
                        attention_cls=torch_attention)
        torch.save({"step": 1, "payload": {"model": m.state_dict()}}, tmp_path / "armA.pt")
        cfg["checkpoints"] = {"A": str(tmp_path / "armA.pt")}
    return cfg


def test_baselines_only_run_and_flag_missing_arms(tmp_path):
    code, report = probe.run(_workspace(tmp_path))
    assert code == probe.EXIT_NO_ARMS and report["arms_evaluated"] == []
    names = set(report["representations"])
    assert names == {"PCA-10", "HVG-20+logreg"}
    for r in report["representations"].values():
        assert 0.0 <= r["cell_type"]["test_macro_f1"] <= 1.0
        assert r["magnitude"]["n_genes"] == 5
        assert r["total_counts"]["secondary"] is True
    assert json.loads((tmp_path / "runs" / "held_out_genes.json").read_text())["genes"]
    print(probe.format_table(report))


def test_arm_included_when_checkpoint_exists(tmp_path, torch_attention):
    cfg = _workspace(tmp_path, with_checkpoint=True, torch_attention=torch_attention)
    code, report = probe.run(cfg, attention_cls=torch_attention)
    assert code == 0 and report["arms_evaluated"] == ["A"]
    assert "arm A" in report["representations"]
    assert "arm A bag-of-genes" in report["representations"]  # SPEC open question 4
    assert report["representations"]["arm A"]["dim"] == TRUNK["d_model"]
    assert probe.format_table(report).count("\n") >= 5


def test_held_out_genes_are_removed_from_the_input(tmp_path, torch_attention):
    """The genes the magnitude probe predicts must not appear in either arm's tokens."""
    cfg = _workspace(tmp_path, with_checkpoint=True, torch_attention=torch_attention)
    probe.run(cfg, attention_cls=torch_attention)
    held = json.loads((tmp_path / "runs" / "held_out_genes.json").read_text())["genes"]
    tokens_dir = tmp_path / "data" / "toy" / "tokens"
    td = GeneTokenDict.load(tokens_dir / "token_dictionary.json")
    held_tokens = {td.token_of[g] for g in held}

    # Re-derive the probe-time tokenization the same way probe.run does.
    import scipy.sparse as sp_

    ad = __import__("anndata").read_h5ad(tmp_path / "data" / "raw" / "toy.h5ad")
    counts = sp_.csr_matrix(ad.X)
    exclude = np.zeros(len(td.genes), dtype=bool)
    exclude[[td.genes.index(g) for g in held]] = True
    arrays = tokenize_matrix(counts, np.asarray(counts.sum(1)).ravel(), np.ones(len(td.genes)),
                             TokenizerConfig(seq_len=24, n_bins=11), exclude=exclude)
    assert not held_tokens & set(arrays["arm_a_tokens"].ravel().tolist())
    assert not held_tokens & set(arrays["arm_b_genes"].ravel().tolist())
    # ...but they ARE present without the exclusion, so the check is not vacuous.
    plain = tokenize_matrix(counts, np.asarray(counts.sum(1)).ravel(), np.ones(len(td.genes)),
                            TokenizerConfig(seq_len=24, n_bins=11))
    assert held_tokens & set(plain["arm_a_tokens"].ravel().tolist())


def test_held_out_genes_selected_from_train_only(tmp_path):
    cfg = _workspace(tmp_path)
    code, _ = probe.run(cfg)
    assert code == probe.EXIT_NO_ARMS
    first = json.loads((tmp_path / "runs" / "held_out_genes.json").read_text())["genes"]

    # Corrupt every val/test cell in the h5ad; the selection must not move. (Cells stay
    # non-empty: an all-zero cell has no depth and could not be normalized at all.)
    ad = __import__("anndata").read_h5ad(tmp_path / "data" / "raw" / "toy.h5ad")
    X = ad.X.toarray()
    X[120:] = np.tile(np.r_[np.full(N_GENES // 2, 500.0), np.zeros(N_GENES - N_GENES // 2)],
                      (N_CELLS - 120, 1))
    ad.X = sp.csr_matrix(X)
    ad.write_h5ad(tmp_path / "data" / "raw" / "toy.h5ad")
    probe.run(cfg)
    assert json.loads((tmp_path / "runs" / "held_out_genes.json").read_text())["genes"] == first


def test_too_few_eligible_genes_is_an_error(tmp_path):
    cfg = _workspace(tmp_path)
    cfg["held_out_genes"]["n_genes"] = N_GENES + 1
    with pytest.raises(ValueError, match="need"):
        probe.run(cfg)
