# Project rules

Read `SPEC.md` first. It is the source of truth. These rules govern how to work in this repo.

## What this project is

A from-scratch single-cell transformer built to answer one question: does rank value encoding
discard expression magnitude in a way that matters downstream? Two arms, identical trunk, only the
input representation differs.

**The goal is the owner's technical understanding, not a product.** No users, no demo, no
state-of-the-art. A null result is a successful outcome; not finishing is the only failure.

## Hard rules

1. **Never commit data or checkpoints.** No `.h5ad`, `.npy`, `.pt`, or anything under `data/`,
   `checkpoints/`, `runs/`. Check `git status` before every commit. A single committed atlas file
   permanently bloats the repo.

2. **M3 is a gate, not a milestone.** The overfit check (loss → ~0 on 100 cells) must pass before
   any real training run. If it fails, stop and report. Do not proceed to M4. A broken masked-LM
   still produces a nice decreasing loss curve, so this check is the only thing standing between
   the project and uninterpretable results.

3. **Never compare the two arms by pretraining loss.** Their objectives differ in difficulty, so
   cross-arm loss comparison is invalid. Comparison happens only through frozen linear probes on
   identical downstream tasks. See SPEC.md section 3.

4. **The owner writes the attention implementation (M1).** Do not implement multi-head attention.
   Scaffold around it, write the equivalence test against `nn.MultiheadAttention`, leave the
   implementation body as `raise NotImplementedError` with a docstring describing the expected
   shapes. This is the highest-value learning step in the project and it is reserved.

5. **Gene medians and splits come from the training split only.** Computing them over the full
   dataset leaks into the probes. There must be a test asserting this.

6. **Every non-obvious choice gets an ADR** in `docs/decisions/NNN-short-title.md`, written at the
   time of the decision, in the same commit as the code. Four fields: **Date, Decision, Why,
   Alternative rejected.** Any deviation from SPEC.md requires one. An unexplained deviation is a
   bug.

7. **Commit per milestone**, message prefixed with the milestone: `M2: tokenizers for both arms`.

## Working style

- Small, verifiable steps. Prefer a failing test that describes intent over a large untested change.
- Determinism matters: seed everything, write configs to disk, make runs reproducible from config
  alone.
- Both arms must receive identical data order, step count, and seed. Verify this explicitly rather
  than assuming it.
- Mark GPU-dependent tests with `@pytest.mark.gpu` so CI stays CPU-only and green.
- If something in SPEC.md looks wrong, say so and write an ADR. Do not silently work around it.

## Do not

- Do not add a web UI, dashboard, or demo.
- Do not add model-serving, caching layers, or a CLI beyond what the experiment needs.
- Do not pursue state-of-the-art performance or add architectural tricks not in SPEC.md.
- Do not install heavyweight dependencies without asking. `torch`, `anndata`, `scanpy`,
  `numpy`, `pandas`, `scikit-learn`, `pytest` are the intended set.
