# 003 - Ruff config, strict pytest markers, configs/.gitkeep
Date: 2026-12-19
Decision: Configure ruff (line length 100, py311 target), run pytest with --strict-markers, and keep configs/ tracked with a .gitkeep.
Why: Line length matches the existing docs; strict markers turn a mistyped `gpu` marker into an error rather than a test that silently runs in CPU CI; git does not track empty directories.
Alternative rejected: Ruff defaults (88 columns) and lenient markers, where a typo like `@pytest.mark.gpus` would put a GPU test into CPU-only CI.
