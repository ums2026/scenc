"""M3 gate: the overfit check. HARD ASSERT (SPEC 7.5, CLAUDE.md rule 2).

    python -m scenc.pilot configs/pilot.json

For each arm, the real model (SPEC trunk, real token dictionary, hand-written attention) must
drive its masked-prediction loss below `threshold` on a fixed batch of 100 training cells with
fixed masks. If either arm fails, or the model cannot run at all, this exits non-zero with a
message saying why. It never warns and continues: M4 must not start unless this passes.

On CPU the cells are cut to their top `seq_len - 1` genes so the check takes minutes; the model
itself is unchanged (ADR 017).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scenc.model import build_model, count_parameters
from scenc.splits import read_splits
from scenc.tokenizer import GeneTokenDict
from scenc.train import TokenData, TrainConfig, make_batch, masked_loss, train
from scenc.trunk import TrunkConfig

EXIT_FAILED = 1
EXIT_NOT_RUNNABLE = 2
LEAK_FACTOR = 10  # fresh-mask loss below 10x the threshold means the labels are visible


def training_rows(split_path: Path, n: int) -> np.ndarray:
    """Row indices of the first n training cells, in split-file order (= token row order)."""
    splits = list(read_splits(split_path).values())
    rows = np.array([i for i, s in enumerate(splits) if s == "train"][:n])
    if len(rows) < n:
        raise ValueError(f"only {len(rows)} training cells, need {n}")
    return rows


def resolve_device(name: str | None) -> str:
    """'auto' (or None) picks cuda when available, else cpu."""
    if name in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def overfit_arm(arm: str, data: TokenData, vocab_size: int, model_seq_len: int, n_bins: int,
                trunk: TrunkConfig, oc: dict, out_dir: Path, attention_cls=None,
                device: str = "cpu") -> dict:
    torch.manual_seed(oc["seed"])
    kwargs = {} if attention_cls is None else {"attention_cls": attention_cls}
    model = build_model(arm, vocab_size, model_seq_len, n_bins, trunk, **kwargs)
    cfg = TrainConfig(
        seed=oc["seed"], steps=oc["max_steps"], batch_size=len(data), lr=oc["lr"],
        warmup_steps=oc["warmup_steps"], schedule="constant", mask_rate=oc["mask_rate"],
        grad_clip=oc.get("grad_clip", 1.0), fixed_masks=True,
        log_path=str(out_dir / f"overfit_arm_{arm}.jsonl"), log_every=oc.get("log_every", 50),
        stop_below=oc["threshold"],
    )
    (out_dir / f"overfit_arm_{arm}.jsonl").unlink(missing_ok=True)
    history = train(model, data, cfg, vocab_size, device=device)
    final = history[-1]
    fresh = fresh_mask_loss(model, data, cfg, vocab_size, device)
    memorized = final["loss"] < oc["threshold"]
    leak_suspected = fresh < LEAK_FACTOR * oc["threshold"]
    return {"arm": arm, "passed": memorized and not leak_suspected,
            "memorized": memorized, "leak_suspected": leak_suspected,
            "final_loss": final["loss"], "first_loss": history[0]["loss"],
            "fresh_mask_loss": fresh, "steps": final["step"] + 1,
            "parameters": count_parameters(model)}


@torch.no_grad()
def fresh_mask_loss(model, data: TokenData, cfg: TrainConfig, vocab_size: int,
                    device: str = "cpu") -> float:
    """Loss on the same cells with masks it never trained on (mask step 1, not 0).

    A model that memorized its fixed masks does badly here. A model that still scores near zero
    is reading the labels from its input: label leakage (SPEC section 8).
    """
    model.eval()
    rows = np.arange(len(data))
    batch = make_batch(model.arm, data, rows, 1, cfg, vocab_size, getattr(model, "mask_value", -1))
    return masked_loss(model, {k: v.to(device) for k, v in batch.items()}).item()


def run(pilot_cfg: dict, attention_cls=None) -> tuple[int, dict]:
    data_cfg = json.loads(Path(pilot_cfg["data_config"]).read_text())
    tissue = Path(data_cfg["data_dir"]) / data_cfg["dataset"]["name"]
    tokens_dir = tissue / "tokens"
    meta = json.loads((tokens_dir / "tokens_meta.json").read_text())
    vocab_size = len(GeneTokenDict.load(tokens_dir / "token_dictionary.json"))
    trunk = TrunkConfig(**pilot_cfg["trunk"])
    oc = pilot_cfg["overfit"]

    rows = training_rows(tissue / "splits" / "splits.tsv", oc["n_cells"])
    data = TokenData.load(tokens_dir).subset(rows, seq_len=oc["seq_len"])
    out_dir = Path(pilot_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(pilot_cfg.get("device"))
    report = {"config": pilot_cfg, "device": device, "arms": {}}
    for arm in ("A", "B"):
        report["arms"][arm] = overfit_arm(
            arm, data, vocab_size, meta["tokenizer"]["seq_len"], meta["tokenizer"]["n_bins"],
            trunk, oc, out_dir, attention_cls, device,
        )
    (out_dir / "overfit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    ok = all(r["passed"] for r in report["arms"].values())
    return (0 if ok else EXIT_FAILED), report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M3 overfit gate")
    p.add_argument("config", type=Path)
    args = p.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    try:
        code, report = run(cfg)
    except NotImplementedError as e:
        print(f"OVERFIT CHECK CANNOT RUN: {e}", file=sys.stderr)
        print("M3 gate NOT passed. Do not start M4.", file=sys.stderr)
        return EXIT_NOT_RUNNABLE
    print(f"device: {report['device']}")
    for arm, r in report["arms"].items():
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"arm {arm}: {verdict}  loss {r['first_loss']:.3f} -> {r['final_loss']:.4f} "
              f"in {r['steps']} steps (threshold {cfg['overfit']['threshold']}); "
              f"fresh-mask loss {r['fresh_mask_loss']:.3f}; "
              f"params total {r['parameters']['total']:,}, trunk {r['parameters']['trunk']:,}")
        if not r["memorized"]:
            print(f"arm {arm}: could not memorize 100 cells. Model, loss or optimizer is "
                  "miswired.", file=sys.stderr)
        if r["leak_suspected"]:
            print(f"arm {arm}: near-zero loss on masks it never trained on. The masked labels "
                  "are visible in the input: label leakage.", file=sys.stderr)
    if code != 0:
        print("OVERFIT CHECK FAILED. M3 gate NOT passed. Do not start M4.", file=sys.stderr)
    else:
        print("M3 gate passed: both arms overfit 100 cells.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
