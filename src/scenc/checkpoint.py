"""Checkpoint every N steps to a configurable directory (e.g. Google Drive) and resume from latest.

Colab disconnects mid-run (SPEC.md section 6), so a training loop must be killable at any moment
and resumable to the *same* trajectory. Three properties make that hold:

1. Writes are atomic: a checkpoint is written to a temporary file and renamed into place, so a
   kill mid-write leaves the previous checkpoint intact and never a truncated "latest".
2. RNG state (python, numpy, torch CPU, and CUDA if present) is saved and restored with the model
   and optimizer, so dropout and data shuffling continue exactly where they left off.
3. The step number is saved; the loop resumes at step + 1.

Usage:
    ckpt = CheckpointManager(dir, every_n_steps=500, keep_last=3)
    state = ckpt.load_latest()
    start = 0 if state is None else restore(state) + 1   # caller restores model/optim/rng
    for step in range(start, total):
        ...
        ckpt.maybe_save(step, lambda: {"model": m.state_dict(), "optim": o.state_dict(),
                                       "rng": capture_rng_state()})
"""

from __future__ import annotations

import os
import random
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

_NAME = re.compile(r"^step_(\d{9})\.pt$")


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class CheckpointManager:
    def __init__(self, directory: str | Path, every_n_steps: int, keep_last: int = 3):
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be >= 1")
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1")
        self.directory = Path(directory)
        self.every_n_steps = every_n_steps
        self.keep_last = keep_last
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, step: int) -> Path:
        return self.directory / f"step_{step:09d}.pt"

    def checkpoints(self) -> list[tuple[int, Path]]:
        """Completed checkpoints, oldest first. Temporary files from interrupted writes are ignored."""
        found = []
        for p in self.directory.iterdir():
            m = _NAME.match(p.name)
            if m:
                found.append((int(m.group(1)), p))
        return sorted(found)

    def latest(self) -> Path | None:
        cps = self.checkpoints()
        return cps[-1][1] if cps else None

    def should_save(self, step: int) -> bool:
        """Save after step indices every_n_steps-1, 2*every_n_steps-1, ... (0-based steps)."""
        return (step + 1) % self.every_n_steps == 0

    def save(self, step: int, payload: dict) -> Path:
        final = self.path_for(step)
        tmp = final.with_name(final.name + f".tmp-{os.getpid()}")
        with open(tmp, "wb") as f:
            torch.save({"step": step, "payload": payload}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
        for _, old in self.checkpoints()[: -self.keep_last]:
            old.unlink(missing_ok=True)
        return final

    def maybe_save(self, step: int, make_payload: Callable[[], dict]) -> Path | None:
        """Save if `step` is on the schedule. make_payload is only called when saving."""
        if self.should_save(step):
            return self.save(step, make_payload())
        return None

    def load_latest(self, map_location: str | torch.device = "cpu") -> dict | None:
        """Return {"step": int, "payload": dict} for the newest checkpoint, or None if there is none."""
        p = self.latest()
        if p is None:
            return None
        # weights_only=False: the payload holds numpy/python RNG state, not just tensors. Only load
        # checkpoints this project wrote.
        return torch.load(p, map_location=map_location, weights_only=False)
