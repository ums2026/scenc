# 019 - Cell embedding is the mean over gene tokens, identical for both arms
Date: 2026-12-20
Decision: The frozen cell embedding is the mean of the final hidden states of a cell's gene tokens, excluding <cls> and padding; "cls" pooling is implemented and tested but is not the default, and whichever is used is used for both arms.
Why: Neither arm's objective puts any loss on <cls>, so its hidden state is untrained in both, while mean pooling is what Geneformer uses for cell embeddings and is defined identically for Arm A (ordered) and Arm B (unordered); SPEC section 3 requires the probe procedure to be identical across arms, which this is.
Alternative rejected: scGPT's <cls> state (its <cls> is trained by scGPT's extra cell-level objectives, which this project does not implement, so here it would be an arbitrary untrained vector); concatenating both poolings, which doubles the probe dimension and makes the arms harder to compare.
