"""Training loop (M3), shared by both arms.

Determinism (CLAUDE.md): the batch for step s and the masks for (step, cell) are pure functions
of (seed, s), identical for both arms, and the loop resumes from a checkpoint onto exactly the
same trajectory (model, optimizer, scheduler and RNG state are all restored).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scenc.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from scenc.masking import IGNORE, mask_arm_a, mask_arm_b
from scenc.tokenizer import PAD


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    steps: int = 1000
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 100
    schedule: str = "linear"  # "linear": warmup then linear decay to 0; "constant": warmup then flat
    mask_rate: float = 0.15
    grad_clip: float = 1.0
    fixed_masks: bool = False  # overfit check: the same masks at every step
    checkpoint_dir: str | None = None
    checkpoint_every: int = 500
    keep_last: int = 3
    log_path: str | None = None
    log_every: int = 50
    stop_below: float | None = None  # stop early once a step's loss is below this

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TokenData:
    """Tokenized cells. Row i of every array is the same cell."""

    arm_a_tokens: np.ndarray
    arm_b_genes: np.ndarray
    arm_b_values: np.ndarray

    @classmethod
    def load(cls, tokens_dir: str | Path, mmap: bool = True) -> TokenData:
        d = Path(tokens_dir)
        mode = "r" if mmap else None
        return cls(*(np.load(d / f"{k}.npy", mmap_mode=mode)
                     for k in ("arm_a_tokens", "arm_b_genes", "arm_b_values")))

    def subset(self, rows: np.ndarray, seq_len: int | None = None) -> TokenData:
        """Copy of the given rows, optionally cut to seq_len keeping each cell's top genes.

        Arm A rows are cut to their first seq_len positions (the top seq_len - 1 genes); Arm B
        rows keep exactly those genes, still in token-id order, so both arms stay aligned.
        """
        a = np.asarray(self.arm_a_tokens[rows])
        bg = np.asarray(self.arm_b_genes[rows])
        bv = np.asarray(self.arm_b_values[rows])
        if seq_len is None or seq_len >= a.shape[1]:
            return TokenData(a, bg, bv)
        a = a[:, :seq_len].copy()
        new_g = np.full_like(a, PAD)
        new_v = np.zeros_like(a, dtype=bv.dtype)
        for r in range(a.shape[0]):
            keep = np.isin(bg[r], a[r][a[r] != PAD])
            n = int(keep.sum())
            new_g[r, :n], new_v[r, :n] = bg[r, keep], bv[r, keep]
        return TokenData(a, new_g, new_v)

    def __len__(self) -> int:
        return self.arm_a_tokens.shape[0]


def batch_cells(n_cells: int, batch_size: int, seed: int, step: int) -> np.ndarray:
    """Row indices for `step`: consecutive slices of per-epoch permutations seeded by (seed, epoch).
    Identical for both arms, and a pure function of step, so resuming needs no extra state."""
    pos = np.arange(step * batch_size, (step + 1) * batch_size)
    epochs, offsets = pos // n_cells, pos % n_cells
    out = np.empty(batch_size, dtype=np.int64)
    for e in np.unique(epochs):
        perm = np.random.default_rng([seed, int(e)]).permutation(n_cells)
        sel = epochs == e
        out[sel] = perm[offsets[sel]]
    return out


def make_batch(arm: str, data: TokenData, rows: np.ndarray, mask_step: int, cfg: TrainConfig,
               vocab_size: int, mask_value: int) -> dict[str, torch.Tensor]:
    if arm == "A":
        tokens = np.asarray(data.arm_a_tokens[rows])
        x, y = mask_arm_a(tokens, rows, mask_step, cfg.mask_rate, cfg.seed, vocab_size)
        return {"tokens": torch.from_numpy(x.astype(np.int64)),
                "labels": torch.from_numpy(y.astype(np.int64))}
    genes = np.asarray(data.arm_b_genes[rows])
    values = np.asarray(data.arm_b_values[rows]).astype(np.int64)
    v, y = mask_arm_b(genes, values, rows, mask_step, cfg.mask_rate, cfg.seed, mask_value)
    return {"genes": torch.from_numpy(genes.astype(np.int64)), "values": torch.from_numpy(v),
            "labels": torch.from_numpy(y.astype(np.int64))}


def masked_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Cross-entropy over masked positions only. Never compare this value across arms (rule 3)."""
    if model.arm == "A":
        h, _ = model.encode(batch["tokens"])
    else:
        h, _ = model.encode(batch["genes"], batch["values"])
    sel = batch["labels"] != IGNORE
    return F.cross_entropy(model.head(h[sel]), batch["labels"][sel])


def _lr_lambda(cfg: TrainConfig):
    def f(step: int) -> float:
        if cfg.warmup_steps and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.schedule == "constant":
            return 1.0
        if cfg.schedule == "linear":
            span = max(1, cfg.steps - cfg.warmup_steps)
            return max(0.0, 1.0 - (step - cfg.warmup_steps) / span)
        raise ValueError(f"unknown schedule {cfg.schedule!r}")
    return f


def train(model: nn.Module, data: TokenData, cfg: TrainConfig, vocab_size: int,
          device: str | torch.device = "cpu") -> list[dict]:
    """Train `model` on all rows of `data`. Returns the per-step log records.

    The caller seeds and builds the model (same seed for both arms). Resumes from the newest
    checkpoint in cfg.checkpoint_dir if there is one.
    """
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    mask_value = getattr(model, "mask_value", -1)

    ckpt = (CheckpointManager(cfg.checkpoint_dir, cfg.checkpoint_every, cfg.keep_last)
            if cfg.checkpoint_dir else None)
    start = 0
    if ckpt is not None and (state := ckpt.load_latest()) is not None:
        p = state["payload"]
        model.load_state_dict(p["model"])
        opt.load_state_dict(p["optim"])
        sched.load_state_dict(p["sched"])
        restore_rng_state(p["rng"])
        start = state["step"] + 1

    log = open(cfg.log_path, "a") if cfg.log_path else None  # noqa: SIM115 - closed below
    history: list[dict] = []
    t0 = time.time()
    try:
        for step in range(start, cfg.steps):
            rows = (np.arange(len(data)) if cfg.fixed_masks and cfg.batch_size >= len(data)
                    else batch_cells(len(data), cfg.batch_size, cfg.seed, step))
            batch = make_batch(model.arm, data, rows, 0 if cfg.fixed_masks else step, cfg,
                               vocab_size, mask_value)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = masked_loss(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()

            rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.time() - t0, 2)}
            history.append(rec)
            if log is not None:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if cfg.log_every and step % cfg.log_every == 0:
                print(f"[arm {model.arm}] step {step} loss {rec['loss']:.4f}", flush=True)
            if ckpt is not None:
                ckpt.maybe_save(step, lambda: {
                    "model": model.state_dict(), "optim": opt.state_dict(),
                    "sched": sched.state_dict(), "rng": capture_rng_state()})
            if cfg.stop_below is not None and rec["loss"] < cfg.stop_below:
                break
    finally:
        if log is not None:
            log.close()
    return history
