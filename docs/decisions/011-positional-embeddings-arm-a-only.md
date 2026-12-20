# 011 - Positional embeddings in Arm A only
Date: 2026-12-20
Decision: Arm A adds a learned absolute positional embedding to each token, as Geneformer does; Arm B has none, as in scGPT, and sees its genes as an unordered set; both live in the arm-specific input layer, not in the shared trunk.
Why: In Arm A position is the only carrier of magnitude, so dropping it would discard the encoding under test; giving Arm B positions would add a signal scGPT does not have and force an arbitrary gene order (owner's decision).
Alternative rejected: Positional embeddings in both arms, which makes the input layers more alike but gives Arm B a positional signal scGPT doesn't have and a gene order that would have to be chosen arbitrarily.
