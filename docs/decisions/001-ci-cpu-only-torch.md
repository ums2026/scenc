# 001 - Install CPU-only PyTorch in CI
Date: 2026-12-19
Decision: CI installs torch from https://download.pytorch.org/whl/cpu before `pip install -e ".[dev]"`.
Why: Plain `pip install torch` on Linux pulls the multi-GB CUDA build, which a CPU-only runner never uses and which slows every CI run.
Alternative rejected: Pinning a CPU index in pyproject.toml, which would also force CPU torch on Colab where the GPU build is needed.
