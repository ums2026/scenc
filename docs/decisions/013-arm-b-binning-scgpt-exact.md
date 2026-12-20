# 013 - Arm B: scGPT's adaptive binning exactly, 51 bins, before truncation
Date: 2026-12-20
Decision: Arm B bins each cell's nonzero values with scGPT's preprocess.binning (quantile edges at linspace(0, 1, n_bins - 1), random tie-spreading via _digitize) with n_bins = 51 (bins 1..50; 0 = no value), over all the cell's expressed genes before truncation, on raw counts, with the tie-spreading RNG seeded per cell by (seed, cell index).
Why: SPEC open question 5 leaves the bin count to scGPT's choice (51 in its examples); binning before subsampling is what scGPT does; within a cell, normalize_total and log1p are strictly increasing, so binning raw counts gives identical bins; seeding keeps tokenization reproducible.
Alternative rejected: Binning only the kept 511 genes (not scGPT's behaviour, and would stretch the top 18% of expressed genes over all 50 bins); deterministic tie-breaking (diverges from the design being tested on 10x data, where most counts are tied at 1 or 2).
