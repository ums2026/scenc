"""Pretraining both arms (M4 and M5).

    python -m scenc.pretrain configs/train.json

Three preconditions, all checked before a single step runs, because a run that violates one is
wasted GPU time and an uninterpretable result (SPEC section 7.5):

1. **The M3 gate must have passed.** CLAUDE.md rule 2 makes the overfit check a gate, and a gate
   that does not stop the pipeline is not a gate. This reads runs/pilot/overfit_report.json and
   refuses to train unless both arms passed it on the current tokenizer settings.
2. **Both arms must get identical step count, data order and seed.** Not assumed: `verify_arms`
   realizes the actual batches and masks for sampled steps and compares them cell by cell and
   gene by gene (CLAUDE.md working style: "verify this explicitly rather than assuming it").
3. **Every arm's resolved config is written to runs/<arm>/config.json** before training, with the
   checksums of the splits, medians and token dictionary it will use, so the run is reproducible
   from the config alone (SPEC M4 "done when").

The two arms are trained in sequence in one process. Their pretraining losses are NOT comparable
(CLAUDE.md rule 3); only M6's probes compare them.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from scenc import prepare as prep
from scenc import tokenizer as tok
from scenc.checkpoint import CheckpointManager
from scenc.masking import IGNORE
from scenc.model import build_model, count_parameters
from scenc.train import TokenData, TrainConfig, batch_cells, make_batch, train
from scenc.trunk import TrunkConfig

EXIT_GATE_NOT_PASSED = 4
EXIT_ARMS_DIVERGE = 5
ARMS = ("A", "B")


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=False, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def require_gate_passed(report_path: Path, trunk_cfg: dict) -> dict:
    """Refuse to train unless the M3 overfit gate passed for both arms (CLAUDE.md rule 2).

    The gate vouches for a specific model, so a trunk config that differs from the one the gate
    ran on makes the gate stale and the refusal stands.
    """
    if not report_path.exists():
        raise RuntimeError(
            f"M3 gate has not been run: {report_path} does not exist. Run `make pilot` first; "
            "CLAUDE.md rule 2 forbids training before the overfit check passes."
        )
    report = json.loads(report_path.read_text())
    failed = [a for a, r in report.get("arms", {}).items() if not r.get("passed")]
    if failed or set(report.get("arms", {})) != set(ARMS):
        raise RuntimeError(
            f"M3 gate did not pass for arms {failed or 'A, B'} in {report_path}. "
            "Fix the model, loss or optimizer and rerun `make pilot`. Do not train."
        )
    gate_trunk = report.get("config", {}).get("trunk")
    if gate_trunk is not None and gate_trunk != trunk_cfg:
        raise RuntimeError(
            f"the M3 gate ran on a different trunk than this run: gate {gate_trunk} vs "
            f"train {trunk_cfg}. Rerun `make pilot` so the gate covers this model."
        )
    return report


def verify_arms(data: TokenData, cfgs: dict[str, TrainConfig], vocab_size: int,
                mask_values: dict[str, int], sample_steps: list[int]) -> dict:
    """Realize batches and masks for both arms and prove they are identical.

    Returns evidence for the run report. Raises RuntimeError naming the first difference found.
    """
    fields = ("seed", "steps", "batch_size", "mask_rate")
    for f in fields:
        values = {a: getattr(cfgs[a], f) for a in ARMS}
        if len(set(values.values())) != 1:
            raise RuntimeError(f"arms differ in {f}: {values}. The comparison would be void.")

    checked = []
    for step in sample_steps:
        rows = {a: batch_cells(len(data), cfgs[a].batch_size, cfgs[a].seed, step) for a in ARMS}
        if not np.array_equal(rows["A"], rows["B"]):
            raise RuntimeError(f"arms see different cells at step {step}")
        batches = {a: make_batch(a, data, rows[a], step, cfgs[a], vocab_size, mask_values[a])
                   for a in ARMS}
        la, lb = batches["A"]["labels"].numpy(), batches["B"]["labels"].numpy()
        genes_b = batches["B"]["genes"].numpy()
        n_masked = 0
        for r in range(len(rows["A"])):
            masked_a = set(la[r][la[r] != IGNORE].tolist())          # Arm A labels ARE the genes
            masked_b = set(genes_b[r][lb[r] != IGNORE].tolist())     # Arm B hides values, not ids
            if masked_a != masked_b:
                raise RuntimeError(
                    f"arms mask different genes at step {step}, row {r}: "
                    f"{len(masked_a ^ masked_b)} genes differ"
                )
            n_masked += len(masked_a)
        checked.append({"step": step, "cells": len(rows["A"]), "masked_genes": n_masked})
    return {"steps_checked": [c["step"] for c in checked],
            "cells_per_step": checked[0]["cells"] if checked else 0,
            "masked_genes_per_step": [c["masked_genes"] for c in checked],
            "identical": True}


def resolved_config(cfg: dict, arm: str, data_cfg: dict, paths: dict, tokenizer_meta: dict,
                    vocab_size: int, device: str, train_cfg: TrainConfig) -> dict:
    """Everything needed to reproduce this arm's run from the config alone (SPEC M4)."""
    return {
        "arm": arm,
        "train": train_cfg.to_dict(),
        "trunk": cfg["trunk"],
        "tokenizer": tokenizer_meta["tokenizer"],
        "vocab_size_with_specials": vocab_size,
        "device": device,
        "data_config": cfg["data_config"],
        "data_config_sha256": prep.sha256_file(Path(cfg["data_config"])),
        "dataset": data_cfg["dataset"],
        "inputs_sha256": {
            "splits": prep.sha256_file(paths["splits"]),
            "gene_medians": prep.sha256_file(paths["medians"]),
            "token_dictionary": prep.sha256_file(paths["tokens"] / "token_dictionary.json"),
            "arm_a_tokens": prep.sha256_file(paths["tokens"] / "arm_a_tokens.npy"),
            "arm_b_genes": prep.sha256_file(paths["tokens"] / "arm_b_genes.npy"),
            "arm_b_values": prep.sha256_file(paths["tokens"] / "arm_b_values.npy"),
        },
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }


def train_config_for(cfg: dict, arm: str, out_dir: Path) -> TrainConfig:
    """One TrainConfig per arm. Only the output paths may differ: everything that touches the
    model, the data order or the masks is shared, and verify_arms re-checks that."""
    ckpt_root = Path(cfg.get("checkpoint_root") or (out_dir / "checkpoints"))
    base = TrainConfig(
        seed=cfg["seed"], steps=cfg["steps"], batch_size=cfg["batch_size"], lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0.0), warmup_steps=cfg["warmup_steps"],
        schedule=cfg.get("schedule", "linear"), mask_rate=cfg["mask_rate"],
        grad_clip=cfg.get("grad_clip", 1.0), checkpoint_every=cfg["checkpoint_every"],
        keep_last=cfg.get("keep_last", 3), log_every=cfg.get("log_every", 50),
    )
    return replace(base, checkpoint_dir=str(ckpt_root / f"arm_{arm}"),
                   log_path=str(out_dir / f"arm_{arm}" / "loss.jsonl"))


def run(cfg: dict, attention_cls=None) -> tuple[int, dict]:
    data_cfg = json.loads(Path(cfg["data_config"]).read_text())
    paths = prep.dataset_paths(data_cfg)
    tokens_meta = json.loads((paths["tokens"] / "tokens_meta.json").read_text())
    td = tok.GeneTokenDict.load(paths["tokens"] / "token_dictionary.json")
    vocab_size = len(td)
    out_dir = Path(cfg["out_dir"])
    device = cfg.get("device", "cpu")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gate = require_gate_passed(Path(cfg["gate_report"]), cfg["trunk"])

    data = TokenData.load(paths["tokens"])
    if cfg.get("seq_len"):  # a shorter run for debugging; the real runs use the tokenized length
        data = data.subset(np.arange(len(data)), seq_len=cfg["seq_len"])

    cfgs = {a: train_config_for(cfg, a, out_dir) for a in ARMS}
    n_bins = tokens_meta["tokenizer"]["n_bins"]
    mask_values = {"A": -1, "B": n_bins}
    sample = sorted({0, 1, cfg["steps"] // 2, max(0, cfg["steps"] - 1)})
    evidence = verify_arms(data, cfgs, vocab_size, mask_values, sample)

    report = {"device": device, "n_cells": len(data), "gate": {
        arm: {k: gate["arms"][arm][k] for k in ("final_loss", "fresh_mask_loss")} for arm in ARMS},
        "arms_identical": evidence, "arms": {}}

    for arm in ARMS:
        arm_dir = out_dir / f"arm_{arm}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        resolved = resolved_config(cfg, arm, data_cfg, paths, tokens_meta, vocab_size, device,
                                  cfgs[arm])
        (arm_dir / "config.json").write_text(json.dumps(resolved, indent=2) + "\n")

        torch.manual_seed(cfg["seed"])
        kwargs = {} if attention_cls is None else {"attention_cls": attention_cls}
        model = build_model(arm, vocab_size, tokens_meta["tokenizer"]["seq_len"], n_bins,
                            TrunkConfig(**cfg["trunk"]), **kwargs)
        history = train(model, data, cfgs[arm], vocab_size, device=device)
        ckpt = CheckpointManager(cfgs[arm].checkpoint_dir, cfgs[arm].checkpoint_every,
                                 cfgs[arm].keep_last)
        if ckpt.latest() is None:  # a run shorter than checkpoint_every would leave nothing
            ckpt.save(history[-1]["step"], {"model": model.state_dict()})
        report["arms"][arm] = {
            "steps_run": len(history),
            "last_step": history[-1]["step"],
            "first_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "checkpoint": str(ckpt.latest()),
            "parameters": count_parameters(model),
            "config": str(arm_dir / "config.json"),
        }

    steps = {a: report["arms"][a]["last_step"] for a in ARMS}
    if len(set(steps.values())) != 1:
        raise RuntimeError(f"arms ran for different step counts: {steps}")
    report["same_step_count"] = True
    (out_dir / "pretrain_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0, report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M4/M5 pretraining for both arms")
    p.add_argument("config", type=Path)
    args = p.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    try:
        code, report = run(cfg)
    except RuntimeError as e:
        msg = str(e)
        print(f"PRETRAINING REFUSED: {msg}", file=sys.stderr)
        return EXIT_GATE_NOT_PASSED if "gate" in msg else EXIT_ARMS_DIVERGE
    print(f"device: {report['device']}  cells: {report['n_cells']}")
    print(f"arms verified identical at steps {report['arms_identical']['steps_checked']}: "
          f"same cells and same masked genes")
    for arm, r in report["arms"].items():
        print(f"arm {arm}: {r['steps_run']} steps, loss {r['first_loss']:.3f} -> "
              f"{r['final_loss']:.4f}, checkpoint {r['checkpoint']}, "
              f"params {r['parameters']['total']:,}")
    print("Pretraining losses are NOT comparable across arms (CLAUDE.md rule 3). "
          "Run `make probe` to compare them.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
