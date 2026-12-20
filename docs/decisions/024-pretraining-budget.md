# 024 - Pretraining budget: 20,000 steps, batch 32, lr 1e-4, 1,000 warmup steps, linear decay
Date: 2026-12-20
Decision: configs/train.json sets 20,000 steps at batch 32 (about 30 epochs over Liver's 21,398 cells), AdamW at lr 1e-4 with weight decay 0.01, 1,000 warmup steps then linear decay to zero, gradient clipping at 1.0, checkpointing every 500 steps, identical for both arms.
Why: SPEC fixes the model and the mask rate but not the optimizer schedule; these are the BERT/Geneformer defaults scaled to a 10M-parameter model, warmup is what SPEC section 8 names as the usual cure for an immediately plateauing loss, and 500 steps between checkpoints bounds what a Colab disconnect can cost to a few minutes (SPEC section 6).
Alternative rejected: A fixed wall-clock budget per arm, which would give the arms different step counts and void the comparison SPEC requires; no warmup, which SPEC section 8 predicts would plateau.
