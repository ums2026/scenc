"""Checkpoint/resume: a loop SIGKILLed mid-run and resumed must end exactly where an
uninterrupted run ends."""

import os
import signal
import subprocess
import sys
import textwrap

import pytest
import torch

from scenc.checkpoint import CheckpointManager

# A dummy training loop. Data for each step comes from the global torch RNG and the model uses
# dropout, so resuming only matches the uninterrupted run if RNG state is restored correctly.
LOOP = textwrap.dedent(
    """
    import os, random, sys
    import numpy as np, torch
    from scenc.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state

    ckpt_dir, out, total, kill_at = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ckpt = CheckpointManager(ckpt_dir, every_n_steps=3, keep_last=2)

    start = 0
    state = ckpt.load_latest()
    if state is not None:
        model.load_state_dict(state["payload"]["model"])
        opt.load_state_dict(state["payload"]["optim"])
        restore_rng_state(state["payload"]["rng"])
        start = state["step"] + 1
    print("start", start, flush=True)

    for step in range(start, total):
        x = torch.randn(4, 8) + float(np.random.rand())
        loss = model(x).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step == kill_at:
            os.kill(os.getpid(), 9)  # SIGKILL: no cleanup, no chance to save
        ckpt.maybe_save(step, lambda: {"model": model.state_dict(), "optim": opt.state_dict(),
                                       "rng": capture_rng_state()})
    torch.save(model.state_dict(), out)
    """
)


def _run(tmp_path, ckpt_dir, out, total, kill_at):
    script = tmp_path / "loop.py"
    script.write_text(LOOP)
    return subprocess.run(
        [sys.executable, str(script), str(ckpt_dir), str(out), str(total), str(kill_at)],
        check=False, capture_output=True, text=True, timeout=120,
    )


@pytest.mark.skipif(os.name != "posix", reason="uses SIGKILL")
def test_killed_and_resumed_matches_uninterrupted(tmp_path):
    total = 20
    ref = _run(tmp_path, tmp_path / "ref_ckpt", tmp_path / "ref.pt", total, kill_at=-1)
    assert ref.returncode == 0, ref.stderr

    killed = _run(tmp_path, tmp_path / "ckpt", tmp_path / "out.pt", total, kill_at=10)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert not (tmp_path / "out.pt").exists()
    # Saves happen after steps 2, 5, 8; the kill at step 10 lands before the step-11 save.
    assert CheckpointManager(tmp_path / "ckpt", 3).latest().name == "step_000000008.pt"

    resumed = _run(tmp_path, tmp_path / "ckpt", tmp_path / "out.pt", total, kill_at=-1)
    assert resumed.returncode == 0, resumed.stderr
    assert "start 9" in resumed.stdout

    a, b = torch.load(tmp_path / "ref.pt"), torch.load(tmp_path / "out.pt")
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_resume_with_no_checkpoint_returns_none(tmp_path):
    assert CheckpointManager(tmp_path, every_n_steps=5).load_latest() is None


def test_schedule_and_pruning(tmp_path):
    m = CheckpointManager(tmp_path, every_n_steps=2, keep_last=2)
    saved = [s for s in range(10) if m.maybe_save(s, lambda s=s: {"x": s})]
    assert saved == [1, 3, 5, 7, 9]
    assert [s for s, _ in m.checkpoints()] == [7, 9]
    assert m.load_latest() == {"step": 9, "payload": {"x": 9}}


def test_partial_write_is_ignored(tmp_path):
    m = CheckpointManager(tmp_path, every_n_steps=1)
    m.save(4, {"x": 4})
    (tmp_path / "step_000000005.pt.tmp-123").write_bytes(b"truncated")
    assert m.load_latest()["step"] == 4
