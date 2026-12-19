# 010 - Trunk: post-LN blocks, ReLU feed-forward, embeddings and heads kept outside
Date: 2026-12-19
Decision: The shared Trunk is a stack of post-LayerNorm encoder blocks with a ReLU feed-forward (no final norm), takes embedded tokens plus a padding mask, and contains no embeddings, positional encodings, <cls> token or heads; dropout defaults to 0 and is set per run.
Why: SPEC leaves block wiring unspecified; Geneformer (BERT, hidden_act relu) and scGPT (nn.TransformerEncoderLayer defaults) both use post-LN with ReLU, so matching them adds no trick the field doesn't use, and keeping every input-side component out of the trunk makes "identical trunk" true by construction.
Alternative rejected: Pre-LN (more forgiving without warmup, but neither model being compared uses it; kept as norm_first=True for M3 if needed, with its own ADR); GELU (a change from both reference models).
