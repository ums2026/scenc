# 006 - Keep only 10x 3' v3 cells
Date: 2026-12-19
Decision: configs/data.json sets dataset.assays = ["10x 3' v3"]; other cells are dropped before splitting, so splits, medians and probes never see them (Liver: 22,214 -> 21,398 cells, 816 Smart-seq2 dropped).
Why: Tabula Sapiens mixes 10x (median ~8-12k total counts) with Smart-seq2 (median 0.3-2M, full-length); a 30-200x depth gap is exactly the magnitude signal under test, so mixing assays would confound the comparison between arms.
Alternative rejected: Keeping all assays (SPEC as written) and relying on depth normalization, which rescales totals but not the different gene-detection profile of full-length protocols.
