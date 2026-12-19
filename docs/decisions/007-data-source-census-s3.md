# 007 - Download Tabula Sapiens h5ads from the CELLxGENE Census S3 bucket, release 2025-01-30
Date: 2026-12-19
Decision: Per-tissue h5ads come from cellxgene-census-public-us-west-2/cell-census/2025-01-30/h5ads/<dataset_id>.h5ad, with dataset_id and file sha256 pinned in configs/data.json.
Why: 2025-01-30 is the current LTS census release, so the file is kept and immutable; it is the same h5ad CELLxGENE serves, and S3 is reachable from both this environment and Colab.
Alternative rejected: datasets.cellxgene.cziscience.com and figshare (not reachable from this environment; figshare is the older Tabula Sapiens v1 release); the census Python API (heavy TileDB dependency for one file download).
