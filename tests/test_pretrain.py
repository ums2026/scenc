"""M4/M5: the preconditions must hold and must actually stop the run when they don't."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from scenc import pretrain
from scenc.tokenizer import GeneTokenDict, TokenizerConfig, tokenize_matrix
from scenc.train import TokenData

N_GENES, N_CELLS = 80, 40
TRUNK = {"n_layers": 2, "d_model": 16, "n_heads": 4, "d_ff": 32, "dropout": 0.0,
         "norm_first": False}


def _workspace(tmp_path, gate_passed=True, gate_trunk=None, steps=6):
    data_dir = tmp_path / "data"
    tissue = data_dir / "toy"
    rng = np.random.default_rng(0)
    dense = rng.poisson(2.0, size=(N_CELLS, N_GENES)) * (rng.random((N_CELLS, N_GENES)) < 0.4)
    tcfg = TokenizerConfig(seq_len=24, n_bins=11)
    tokenize_matrix(sp.csr_matrix(dense), dense.sum(1) + 50.0, np.ones(N_GENES), tcfg,
                    out_dir=tissue / "tokens")
    GeneTokenDict([f"G{i}" for i in range(N_GENES)]).save(
        tissue / "tokens" / "token_dictionary.json")
    (tissue / "tokens" / "tokens_meta.json").write_text(json.dumps({"tokenizer": tcfg.to_dict()}))
    (tissue / "splits").mkdir(parents=True, exist_ok=True)
    (tissue / "splits" / "splits.tsv").write_text("cell_id\tlabel\tsplit\n")
    (tissue / "gene_medians.json").write_text(json.dumps({"meta": {}, "medians": {}}))

    data_cfg_path = tmp_path / "data.json"
    data_cfg_path.write_text(json.dumps({
        "seed": 0, "data_dir": str(data_dir), "label_key": "cell_type", "target_sum": 10000,
        "dataset": {"name": "toy", "dataset_id": "toy"}}))

    gate = tmp_path / "overfit_report.json"
    gate.write_text(json.dumps({
        "config": {"trunk": gate_trunk if gate_trunk is not None else TRUNK},
        "arms": {a: {"passed": gate_passed, "final_loss": 0.005, "fresh_mask_loss": 4.0}
                 for a in ("A", "B")}}))

    return {
        "data_config": str(data_cfg_path), "gate_report": str(gate),
        "out_dir": str(tmp_path / "runs"), "checkpoint_root": str(tmp_path / "ckpt"),
        "device": "cpu", "seed": 0, "steps": steps, "batch_size": 8, "lr": 3e-3,
        "warmup_steps": 2, "schedule": "constant", "mask_rate": 0.15, "grad_clip": 1.0,
        "checkpoint_every": 3, "keep_last": 2, "log_every": 0, "seq_len": 12, "trunk": TRUNK,
    }


def _data(tmp_path):
    return TokenData.load(tmp_path / "data" / "toy" / "tokens")


# --- preconditions ----------------------------------------------------------------------


def test_refuses_without_a_gate_report(tmp_path):
    cfg = _workspace(tmp_path)
    Path(cfg["gate_report"]).unlink()
    with pytest.raises(RuntimeError, match="M3 gate has not been run"):
        pretrain.run(cfg)


def test_refuses_when_the_gate_failed(tmp_path, torch_attention):
    cfg = _workspace(tmp_path, gate_passed=False)
    with pytest.raises(RuntimeError, match="did not pass"):
        pretrain.run(cfg, attention_cls=torch_attention)


def test_refuses_when_the_gate_ran_on_a_different_model(tmp_path, torch_attention):
    stale = {**TRUNK, "n_layers": 4}
    cfg = _workspace(tmp_path, gate_trunk=stale)
    with pytest.raises(RuntimeError, match="different trunk"):
        pretrain.run(cfg, attention_cls=torch_attention)


def test_main_exit_codes(tmp_path, capsys):
    cfg = _workspace(tmp_path, gate_passed=False)
    path = tmp_path / "train.json"
    path.write_text(json.dumps(cfg))
    assert pretrain.main([str(path)]) == pretrain.EXIT_GATE_NOT_PASSED
    assert "PRETRAINING REFUSED" in capsys.readouterr().err


# --- the arms must be identical ---------------------------------------------------------


def test_verify_arms_passes_on_matching_configs(tmp_path):
    cfg = _workspace(tmp_path)
    cfgs = {a: pretrain.train_config_for(cfg, a, tmp_path / "runs") for a in ("A", "B")}
    ev = pretrain.verify_arms(_data(tmp_path), cfgs, N_GENES + 3, {"A": -1, "B": 11}, [0, 1, 5])
    assert ev["identical"] and ev["steps_checked"] == [0, 1, 5]
    assert all(n > 0 for n in ev["masked_genes_per_step"])  # not vacuous


@pytest.mark.parametrize("field,value", [("seed", 7), ("steps", 99), ("batch_size", 4),
                                         ("mask_rate", 0.3)])
def test_verify_arms_rejects_any_budget_difference(tmp_path, field, value):
    cfg = _workspace(tmp_path)
    cfgs = {a: pretrain.train_config_for(cfg, a, tmp_path / "runs") for a in ("A", "B")}
    cfgs["B"] = replace(cfgs["B"], **{field: value})
    with pytest.raises(RuntimeError, match=f"arms differ in {field}"):
        pretrain.verify_arms(_data(tmp_path), cfgs, N_GENES + 3, {"A": -1, "B": 11}, [0])


def test_verify_arms_catches_different_cells(tmp_path, monkeypatch):
    """If the batch order ever stopped being a pure function of (seed, step), this must fire."""
    cfg = _workspace(tmp_path)
    cfgs = {a: pretrain.train_config_for(cfg, a, tmp_path / "runs") for a in ("A", "B")}
    real = pretrain.batch_cells
    calls = {"n": 0}

    def drifting(n_cells, batch_size, seed, step):
        calls["n"] += 1
        rows = real(n_cells, batch_size, seed, step)
        return rows[::-1] if calls["n"] % 2 == 0 else rows  # arm B gets a different order

    monkeypatch.setattr(pretrain, "batch_cells", drifting)
    with pytest.raises(RuntimeError, match="different cells"):
        pretrain.verify_arms(_data(tmp_path), cfgs, N_GENES + 3, {"A": -1, "B": 11}, [0])


def test_verify_arms_catches_different_masked_genes(tmp_path, monkeypatch):
    cfg = _workspace(tmp_path)
    cfgs = {a: pretrain.train_config_for(cfg, a, tmp_path / "runs") for a in ("A", "B")}
    real = pretrain.make_batch

    def shifted(arm, data, rows, step, tcfg, vocab_size, mask_value):
        return real(arm, data, rows, step + (1 if arm == "B" else 0), tcfg, vocab_size, mask_value)

    monkeypatch.setattr(pretrain, "make_batch", shifted)
    with pytest.raises(RuntimeError, match="mask different genes"):
        pretrain.verify_arms(_data(tmp_path), cfgs, N_GENES + 3, {"A": -1, "B": 11}, [0])


# --- a full (tiny) run ---------------------------------------------------------------------


def test_run_trains_both_arms_and_writes_reproducible_configs(tmp_path, torch_attention):
    cfg = _workspace(tmp_path)
    code, report = pretrain.run(cfg, attention_cls=torch_attention)
    assert code == 0 and report["same_step_count"] and report["arms_identical"]["identical"]

    for arm in ("A", "B"):
        r = report["arms"][arm]
        assert r["steps_run"] == cfg["steps"] and r["last_step"] == cfg["steps"] - 1
        assert Path(r["checkpoint"]).exists()
        resolved = json.loads((tmp_path / "runs" / f"arm_{arm}" / "config.json").read_text())
        assert resolved["arm"] == arm
        assert resolved["train"]["seed"] == cfg["seed"]
        assert set(resolved["inputs_sha256"]) == {
            "splits", "gene_medians", "token_dictionary", "arm_a_tokens", "arm_b_genes",
            "arm_b_values"}
        assert resolved["trunk"] == TRUNK and resolved["torch"]
        losses = (tmp_path / "runs" / f"arm_{arm}" / "loss.jsonl").read_text().splitlines()
        assert len(losses) == cfg["steps"]

    a, b = report["arms"]["A"], report["arms"]["B"]
    assert a["parameters"]["trunk"] == b["parameters"]["trunk"]  # identical trunk (SPEC 3)
    assert a["parameters"]["total"] != b["parameters"]["total"]  # not equalized (SPEC 3)



def test_both_arms_share_one_resolved_budget(tmp_path, torch_attention):
    cfg = _workspace(tmp_path)
    pretrain.run(cfg, attention_cls=torch_attention)
    cfgs = [json.loads((tmp_path / "runs" / f"arm_{a}" / "config.json").read_text())["train"]
            for a in ("A", "B")]
    differing = {k for k in cfgs[0] if cfgs[0][k] != cfgs[1][k]}
    assert differing == {"checkpoint_dir", "log_path"}  # only where the outputs go
