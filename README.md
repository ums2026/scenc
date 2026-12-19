# scenc

A from-scratch single-cell transformer, built to answer one question:

> **Does discarding expression magnitude cost the model information that matters downstream?**

Geneformer encodes a cell as a **rank value encoding**: genes ranked by expression normalized by
each gene's nonzero corpus median, zeros dropped, truncated. Magnitude survives only as position.
scGPT instead adds a **binned expression value embedding** to each gene embedding, with adaptive
per-cell bins. The two leading models disagree about whether magnitude is a value or an ordering.

## The two arms

Identical trunk, parameter count, data and step budget. Only the input representation differs.

- **Arm A, rank:** genes sorted by median-normalized expression, zeros dropped, truncated to L.
- **Arm B, value:** gene identity embedding + adaptively binned expression embedding, summed.

Arms are compared **only** through frozen linear probes on identical tasks (cell type, magnitude
recovery), against PCA and HVG + logistic regression baselines, never by pretraining loss.
See [SPEC.md](SPEC.md) for the full design and [CLAUDE.md](CLAUDE.md) for working rules.

## Running tests

```bash
pip install -e ".[dev]"
pytest -m "not gpu"
```

Runs are invoked via `make pilot`, `make train` and `make probe` (not implemented yet).

This is a learning project, not a product.
