# 009 - Attention scaffold: fixed q/k/v/out Linear layout, equivalence tests under strict xfail
Date: 2026-12-19
Decision: MultiHeadAttention fixes its parameters as four nn.Linear(D, D) (q_proj, k_proj, v_proj, out_proj) with load_from_torch() copying nn.MultiheadAttention's weights in, and every test that calls forward() is marked xfail(raises=NotImplementedError, strict=True).
Why: Copying weights needs a known layout, and separate projections keep the per-head split visible in the owner's code; the strict xfail keeps CI green on the stub, still fails any wrong implementation, and fails a correct one until the marker is deleted, so the tests cannot be left silently disabled.
Alternative rejected: A fused (3D, D) in_proj like PyTorch's, which hides the q/k/v split the exercise is about; and skip-if-not-implemented, which would keep passing forever if the marker were forgotten.
