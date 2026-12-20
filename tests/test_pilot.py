"""The M3 gate must pass a correct model and halt (non-zero) on every way of being broken."""

import json

import numpy as np
import pytest
import scipy.sparse as sp

from scenc import pilot
from scenc import train as train_mod
from scenc.splits import write_splits
from scenc.tokenizer import GeneTokenDict, TokenizerConfig, tokenize_matrix

N_GENES = 120


def _workspace(tmp_path):
    """A tiny tokenized dataset on disk, laid out like prepare.py's output."""
    data_dir = tmp_path / "data"
    tissue = data_dir / "toy"
    rng = np.random.default_rng(0)
    n = 40
    dense = rng.poisson(2.0, size=(n, N_GENES)) * (rng.random((n, N_GENES)) < 0.4)
    tcfg = TokenizerConfig(seq_len=32, n_bins=11)
    tokenize_matrix(sp.csr_matrix(dense), dense.sum(1) + 50.0, rng.uniform(0.5, 2, N_GENES),
                    tcfg, out_dir=tissue / "tokens")
    GeneTokenDict([f"G{i}" for i in range(N_GENES)]).save(tissue / "tokens" / "token_dictionary.json")
    (tissue / "tokens" / "tokens_meta.json").write_text(json.dumps({"tokenizer": tcfg.to_dict()}))
    ids = [f"c{i}" for i in range(n)]
    write_splits(tissue / "splits" / "splits.tsv", ids, ["t"] * n,
                 ["train"] * 30 + ["val"] * 5 + ["test"] * 5, {})
    data_cfg = tmp_path / "data.json"
    data_cfg.write_text(json.dumps({"data_dir": str(data_dir), "dataset": {"name": "toy"}}))
    return {
        "data_config": str(data_cfg),
        "out_dir": str(tmp_path / "runs"),
        "trunk": {"n_layers": 2, "d_model": 32, "n_heads": 4, "d_ff": 64},
        "overfit": {"n_cells": 20, "seq_len": 16, "seed": 0, "lr": 3e-3, "warmup_steps": 10,
                    "mask_rate": 0.15, "threshold": 0.02, "max_steps": 600, "log_every": 0},
    }


def test_correct_model_passes(tmp_path, torch_attention):
    code, report = pilot.run(_workspace(tmp_path), attention_cls=torch_attention)
    assert code == 0, report
    for r in report["arms"].values():
        assert r["memorized"] and not r["leak_suspected"]
    assert (tmp_path / "runs" / "overfit_report.json").exists()
    assert (tmp_path / "runs" / "overfit_arm_A.jsonl").exists()


def test_model_that_cannot_learn_fails(tmp_path, torch_attention):
    cfg = _workspace(tmp_path)
    cfg["overfit"].update(lr=0.0, max_steps=20)
    code, report = pilot.run(cfg, attention_cls=torch_attention)
    assert code == pilot.EXIT_FAILED
    assert not any(r["memorized"] for r in report["arms"].values())


def test_label_leakage_is_caught(tmp_path, torch_attention, monkeypatch):
    """If Arm B's masked values stay visible in the input, the gate must fail."""
    real = train_mod.mask_arm_b

    def leaky(genes, values, cells, step, rate, seed, mask_value):
        _, labels = real(genes, values, cells, step, rate, seed, mask_value)
        return values.copy(), labels  # labels set, but nothing actually hidden

    monkeypatch.setattr(train_mod, "mask_arm_b", leaky)
    code, report = pilot.run(_workspace(tmp_path), attention_cls=torch_attention)
    assert code == pilot.EXIT_FAILED
    assert report["arms"]["B"]["leak_suspected"] and not report["arms"]["A"]["leak_suspected"]


def test_main_halts_when_the_model_cannot_run(tmp_path, capsys, monkeypatch):
    """A NotImplementedError anywhere in the model must stop the gate, not crash past it.

    Until 2026-12-20 this was the real state of the repo: attention.forward raised, so the gate
    could not run at all (ADR 009). It is kept because exit 2 must stay distinct from exit 1,
    a model that runs but fails to memorize.
    """
    def unbuildable(*args, **kwargs):
        raise NotImplementedError("attention forward is a stub")

    monkeypatch.setattr(pilot, "build_model", unbuildable)
    cfg_path = tmp_path / "pilot.json"
    cfg_path.write_text(json.dumps(_workspace(tmp_path)))
    assert pilot.main([str(cfg_path)]) == pilot.EXIT_NOT_RUNNABLE
    assert "Do not start M4" in capsys.readouterr().err


def test_too_few_training_cells(tmp_path):
    cfg = _workspace(tmp_path)
    cfg["overfit"]["n_cells"] = 31
    with pytest.raises(ValueError, match="training cells"):
        pilot.run(cfg)
