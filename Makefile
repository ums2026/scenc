# Three entry points, per SPEC.md section 7.5. Bodies arrive with their milestones.
# Each stub exits non-zero so nothing downstream mistakes "not implemented" for success.

.PHONY: pilot train probe

# M0-M3. Minutes, CPU. Must end with the overfit check as a HARD ASSERT (non-zero exit on failure).
pilot:
	python -m scenc.prepare configs/data.json
	@echo "make pilot: M1-M3 not implemented yet (data preparation above is M0b)" >&2; exit 1

# M4-M5. Both arms, one config, shared seed. Must assert identical step count, data order and seed,
# and write runs/<arm>/config.json, before training starts.
train:
	@echo "make train: not implemented (M4-M5)" >&2; exit 1

# M6. Frozen linear probes + PCA/logreg baselines. Prints the results table.
probe:
	@echo "make probe: not implemented (M6)" >&2; exit 1
