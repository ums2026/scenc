# Does rank value encoding throw away information that matters?

A from-scratch single-cell transformer, built to answer one question.

**Owner:** Uma Sthanu
**Started:** 2026-12-19
**License:** Apache-2.0
**Status:** spec, pre-implementation

---

## 1. What this project is for

**Goal: technical depth.** Everything on my record so far uses models other people built —
fine-tuning Geneformer, running SLEAP and UMAP, fitting logistic regression. I have never built the
machinery: tokenization, attention, a training objective, a loop that converges or doesn't. This
project closes that gap by building a single-cell transformer from scratch and training it.

**Explicit non-goals.** No users. No product. No demo. No attempt at state-of-the-art. Not a
benchmark of existing models — that question is already well covered in the literature. If this
produces a shippable artifact, that is a side effect, not the point.

**The deliverable is understanding, plus a defensible opinion about a real design choice in the
field, backed by my own experiment.**


### Repo

Package `scenc`, src layout. `CLAUDE.md` in the repo root holds the working rules for any session
in this repo and is binding alongside this spec.

```
src/scenc/        tests/        docs/decisions/        configs/        .github/workflows/
```

Data, checkpoints and run outputs are never committed — see `.gitignore`. Source atlases are
20-50 GB and a single committed one permanently bloats the repo.

**The multi-head attention implementation in M1 is reserved for the owner.** Agents scaffold the
module and write the equivalence test, and leave the body as `NotImplementedError` with expected
shapes documented. It is the highest-value learning step here and delegating it defeats the point
of the project.

## 2. The question

Geneformer encodes a cell as a **rank value encoding**: genes are ranked by their expression in
that cell, normalized by each gene's nonzero median expression across the pretraining corpus; zeros
are dropped; the sequence is truncated to the model's input size. Expression magnitude appears
*only* as position in an ordering. The values themselves are discarded.

scGPT does the opposite: each token is a gene identity embedding **plus** a binned expression value
embedding, added element-wise, with a `<cls>` token whose final hidden state is the cell
representation. Its binning is adaptive — bin widths adjust so each interval holds an equal
proportion of the expressed genes *within a single cell*.

So the two leading single-cell foundation models disagree about whether expression magnitude is a
value or an ordering.

> **Q: Does discarding expression magnitude cost the model information that matters downstream?**

This is a plausible mechanical explanation for why these models often fail to beat simple baselines
on perturbation tasks. I want to test it myself rather than take it on faith.

### What each outcome would mean

| Result | Interpretation |
|---|---|
| Value encoding clearly wins | Rank encoding is lossy in a way that matters. Supports the "magnitude matters" explanation for weak benchmark performance. |
| No meaningful difference | The bottleneck is elsewhere — data, objective, or the task itself. Also a real answer, and the more likely one. |
| Rank encoding wins | Dropping magnitude is a useful regularizer against batch and depth effects. Would be the most interesting outcome. |
| Neither beats PCA | The most likely outcome of all, and consistent with the literature. Report it plainly. |

**Any of these is a successful project.** The failure mode is not finishing, not a null result.

## 3. Experimental design

Two arms. **Identical transformer trunk, identical data, identical step budget.** The only
difference is the input representation and its objective.

Parameter counts cannot be *exactly* equal: Arm B carries a value-embedding table Arm A lacks. With
weight tying on Arm A's head, the gap is the value table (~n_bins x 256, order 10k params) plus
Arm B's small value head — under 0.2% of a ~10M parameter model. **Report both counts in the
results table and do not compensate by shrinking either trunk.** Equalising by handicapping one
arm's capacity would confound the thing being measured.

- **Arm A — rank.** Rank value encoding. Genes sorted by median-normalized expression, zeros
  dropped, truncated to L. No value embeddings.
- **Arm B — value.** Gene identity embedding + binned expression embedding, added element-wise.
  Same gene set, same truncation, adaptive per-cell binning.

### Pretraining objectives (each arm uses the real model's objective)

- **Arm A: masked gene identity prediction.** Mask positions in the rank sequence; predict which
  gene was there. Head is **weight-tied to the gene embedding table**, so it adds no new parameters.
- **Arm B: masked value prediction.** Mask expression values; predict the bin. Small head
  (256 x n_bins).

These are deliberately the authentic objectives of Geneformer and scGPT respectively. They are also
why cross-arm loss comparison is meaningless — see below.

### The central methodological problem, and its resolution

The two arms cannot share a pretraining objective cleanly. Arm A's natural objective is masked
*gene identity* prediction; Arm B has values available, which makes identity prediction strictly
easier. **Comparing pretraining losses across arms is invalid** and would be the easiest way to
fool myself here.

**Resolution:** pretrain each arm with its own natural objective, then freeze both and compare them
with **linear probes on identical downstream tasks**. Probe performance is comparable; pretraining
loss is not. This is written down because it is the single most important design decision in the
project.

### Probes (identical for both arms, frozen encoder, linear head only)

1. **Cell-type classification** on held-out cells. Macro-F1. Tests general representation quality.
2. **Magnitude recovery — a manipulation check, not the headline.** Predict the expression value
   of genes that *were present in the input sequence*, from the cell embedding. Arm A discarded
   that magnitude by construction, so it should underperform. The purpose is to verify the arms
   actually differ in the way the design claims. If Arm A matches Arm B here, something is wrong
   with the tokenizer, not with the hypothesis.

   Two traps, both of which must be handled explicitly:
   - **Held-out genes must be removed from the input sequence** for both arms, before tokenization,
     using the same held-out gene set. If they stay in the input, the probe measures whether the
     token was copied through, not whether magnitude survived.
   - **Total counts is a weak probe.** Library size correlates with the number of detected genes,
     which both arms see as sequence length. Report it as secondary; do not treat it as evidence.

3. **Perturbation delta** (optional, if time) — predict the expression change for a held-out
   perturbation.

**Which probe answers the question.** Probe 2 establishes that the arms differ. Probes 1 and 3
establish whether that difference *matters downstream*. A result where Arm A loses Probe 2 badly but
ties on Probes 1 and 3 is the most informative possible outcome: magnitude is discarded, and it
turns out not to matter for the tasks anyone cares about.

### Baselines (non-negotiable — without these the numbers mean nothing)

- PCA, 50 components, on log-normalized expression, same probe, same splits.
- HVG selection + logistic regression.

If neither transformer beats PCA, that is the headline result.

## 4. Model

Small on purpose. The question is comparative, so absolute performance is irrelevant and relative
conclusions hold at small scale.

| | |
|---|---|
| Layers | 6 |
| Embedding dim | 256 |
| Attention heads | 4 |
| Feed-forward | 512 |
| Sequence length | **512** (not 2048 — attention is O(L²), this is a 16× saving) |
| Gene vocabulary | ~20–25k, protein-coding |
| Parameters | ~10M, mostly the gene embedding table |

**Depth requirement: implement multi-head attention by hand in M1.** No `nn.MultiheadAttention`,
no `nn.TransformerEncoder`. Then verify numerically against the PyTorch implementation, and only
after it matches, swap in the optimized version for the long runs. Build it, prove it, then use the
fast one. Most of the learning is in this step.

## 5. Data

- Modest public scRNA-seq corpus, **200k–500k cells**, with cell-type labels for the probe.
- Raw counts, Ensembl IDs, total counts per cell retained for normalization.
- **Vocabulary is restricted to protein-coding genes globally** — a fixed, dataset-independent gene
  list, as Geneformer does. This is *not* per-dataset feature selection: no HVG selection, no
  dropping of genes based on variance in this corpus. The distinction matters because per-dataset
  selection leaks dataset statistics into the representation; a fixed vocabulary does not.
- Needs a gene median dictionary (nonzero median expression per gene across the corpus) computed
  once from the training split only — **not** from the full dataset, or the probe leaks.

**Tokenize once, save the integer array, never re-download.** Tokenized 500k cells at L=512 as
int32 is ~1 GB. The source atlas may be 20–50 GB. The real bottleneck in this project is data
engineering and disk, not GPU.

Splits by cell, stratified by cell type, fixed seed, written to disk. Probes and pretraining use
the same split boundaries.

## 6. Compute

The model is small; compute is not the constraint.

Parameters + gradients + Adam states ≈ 160 MB. At L=512 and batch 32–64, activations are a few
hundred MB. This fits comfortably in 16 GB with room to raise the batch size.

**Tier 1 — free Colab (T4, 16 GB). Sufficient to answer the question.** Build, debug, and run the
pilot here. Hours per run, not days.

- **Checkpoint to Drive every few hundred steps.** Colab will disconnect mid-run. An unsaved
  six-hour run is how this project dies.
- Log to a file, not just stdout, for the same reason.

**Tier 2 — Colab Pro, ~$10/month.** Better GPUs, longer sessions, background execution. Buy only
after the pilot works.

**Tier 3 — Stanford clusters. Gated on a faculty PI, which I don't have yet.** Sherlock is open to
faculty and their research teams. Marlowe gives new PIs 5,000 free introductory GPU-hours per ~12
week cycle, then bills at roughly $0.20–0.25 per GPU-hour; 5,000 hours is far more than this
project needs. But faculty submit the applications, not students.

**Consequence for sequencing: do not wait on cluster access.** Run the pilot on free Colab, get a
result, and use the working prototype as the pitch to a lab. "I built this, I need compute to
scale it" is a much stronger approach to a PI than an email about interests. The compute follows
the project.

## 7. Milestones

| # | Deliverable | Done when |
|---|---|---|
| **M0a** | Repo, env, CI, Makefile skeleton, ADR format, LICENSE | CI green on a smoke test; `make` targets exist |
| **M0b** | Data download, splits, gene median dict, **checkpoint/resume utility** | Splits saved; medians computed from train only; test asserts no leakage; a run can be killed and resumed from Drive |
| **M1** | **Attention implemented by hand** + tiny transformer trunk | Hand-rolled attention matches `nn.MultiheadAttention` to within float tolerance, proven by a test |
| **M2** | Tokenizers for both arms | Round-trip tests; Arm A drops zeros and sorts correctly; Arm B bins per cell, equal-proportion |
| **M3** | Training loop + **overfit check** | Model drives loss to ~0 on 100 cells. *Do not proceed until this passes.* |
| **M4** | Arm A pretrained | Checkpoint saved, loss curve logged, run reproducible from config |
| **M5** | Arm B pretrained | Same budget as Arm A, verified identical step count and data order seed |
| **M6** | Probes + PCA/logreg baselines | Table: both arms vs both baselines, all three probes |
| **M7** | Write-up | 2 pages: question, design, result, what I'd do differently |

**M3 is the gate.** Overfitting a tiny batch to near-zero loss is the single best test that the
model, loss, and optimizer are wired correctly. Almost every from-scratch training bug shows up
here and nowhere else.

## 7.5 How runs are invoked

Three commands, not seven. The milestones are verification boundaries, not separate work sessions.

```
make pilot    # M0-M3. Minutes, CPU. Ends with the overfit check as a HARD ASSERT.
make train    # M4-M5. Both arms, one config, shared seed. Hours, unattended.
make probe    # M6. Probes + PCA/logreg baselines. Prints the results table.
```

**`make pilot` must halt on a failed overfit check**, with a non-zero exit code and a clear message.
It does not warn and continue. This is the one gate in the project and it only works if it stops
the pipeline.

**`make train` must assert that both arms received identical step count, data order and seed**
before it starts, and write the resolved config for each arm to `runs/<arm>/config.json`. If the
arms diverge in anything but the input representation, the comparison is void and the run is wasted
GPU time.

Why not a single `make all`: the likely outcome of this experiment is a null result, and a null is
only interpretable if the machinery was independently verified first. Collapsing the gate makes a
real null indistinguishable from two identically broken encoders. The staging *is* the evidence.

## 8. What will probably go wrong

Written in advance so I recognize it rather than panic.

- **Loss plateaus immediately.** Usually learning rate or missing warmup. Check M3 still passes.
- **Loss goes to zero suspiciously fast.** Label leakage — the masked token is visible somewhere.
- **Arm B outperforms on pretraining loss.** Expected and meaningless. Only probes count.
- **Both arms lose to PCA.** Most likely outcome. It is a result, not a failure.
- **Padding dominates throughput.** Sequences are variable length because zeros are dropped. If
  bucketing by length is added, **restore original cell order before writing embeddings** — and
  test it.
- **Colab disconnects.** Covered by checkpointing. If this is not done in M0, it will cost a run.

## 9. Decision log (required)

Every non-obvious choice gets `docs/decisions/NNN-title.md` at the time it is made:

```
# 003 - Compare arms by linear probe, not pretraining loss
Date: 2026-12-19
Decision: Pretrain each arm with its natural objective; compare only via frozen linear probes.
Why: The objectives differ in difficulty, so cross-arm loss comparison is meaningless.
Alternative rejected: Forcing a shared objective, which would handicap one arm by construction.
```

Any deviation from this spec requires an entry. An unexplained deviation is a bug.

## 10. Open questions

1. ~~Which corpus~~ — resolved: Tabula Sapiens, per tissue. See section 5.
2. Mask rate — 15% by default, untested here. Same rate for both arms.
3. ~~Adaptive vs fixed bins~~ — resolved: adaptive, to match the real design being tested.
4. **Is the gene embedding table so dominant that both arms mostly learn gene identity, and the
   encoding barely matters?** Still open, and the most likely explanation for a null result. Worth
   checking by comparing against a bag-of-genes baseline with no transformer at all.
5. Number of bins for Arm B. scGPT's choice; pick one and record it in an ADR.

## 11. Today's target

M0 and M1. Data pipeline while sharp, hand-rolled attention while sharp. Nothing trains today.
