# 022 - CLAUDE.md rule 4 lifted: the agent wrote the attention forward pass
Date: 2026-12-20
Decision: At the owner's explicit instruction on 2026-12-20, overriding CLAUDE.md rule 4 and SPEC.md section 1, the agent implemented MultiHeadAttention.forward; the RESERVED strict-xfail markers (ADR 009) are removed and all 29 equivalence tests now run.
Why: The owner asked for it directly after being told that rule 4 reserved this body, that SPEC calls it the highest-value learning step, and that reading a finished implementation cannot be undone; the owner owns the rule and chose to lift it, and leaving a rule in place that the code violates would be worse than recording the override.
Alternative rejected: Declining and giving a guided derivation instead, which the owner was offered and did not take; silently implementing it without this ADR, which CLAUDE.md rule 6 forbids and which would leave rule 4 contradicting the code.
