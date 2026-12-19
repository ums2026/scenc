# 008 - Declare scipy as a direct dependency
Date: 2026-12-19
Decision: Add scipy to pyproject.toml dependencies.
Why: medians.py and prepare.py import scipy.sparse directly; it was already installed transitively by anndata, scanpy and scikit-learn, so this adds nothing to the environment, it only stops relying on someone else's dependency list.
Alternative rejected: Leaving it implicit, which works until an upstream package drops it.
