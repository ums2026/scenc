# 015 - Arm input layers, heads, and embedding initialization
Date: 2026-12-20
Decision: Each arm sums its embeddings (A: gene + position; B: gene + value bin), applies LayerNorm then dropout, and feeds the shared trunk; Arm A's head is the gene embedding table transposed (weight-tied, no bias), Arm B's is Linear(256, 51) without bias; all embeddings are initialized N(0, 0.02) with the padding row zeroed. Arm B adds value index 51 as its <mask> value.
Why: SPEC section 3 fixes the objectives and weight tying; LayerNorm on summed embeddings is what BERT, Geneformer and scGPT all do; nn.Embedding's default N(0, 1) gives Arm A initial logits with std ~16 (loss ~151 instead of ln(18629) ~ 9.8), which wastes the first hundred steps unlearning its own initialization.
Alternative rejected: An untied Linear head for Arm A (SPEC requires tying so no parameters are added); a separate <mask> gene token for Arm B (its masking hides the value, not the gene identity).
