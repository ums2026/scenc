# 005 - 80/10/10 cell-level splits; cell types too small to split go to train
Date: 2026-12-19
Decision: Per cell type, a seeded permutation assigns round(0.1n) cells to test, round(0.1n) to val, the rest to train; a type where that would leave no training cell goes entirely to train and is listed in splits.json as train_only_labels.
Why: SPEC fixes cell-level stratified splits but not the fractions; 10% each keeps every Liver cell type (smallest: 8 cells) in all three splits, and a class absent from train could never be learned by the probe.
Alternative rejected: sklearn's train_test_split(stratify=...), which errors on any class with fewer than 2 members and hides its rounding rules.
