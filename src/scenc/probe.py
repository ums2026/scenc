"""M6 entry point: probes for both arms plus the baselines, printing the results table.

    python -m scenc.probe configs/probe.json

The baselines need no checkpoint and run today. An arm is included only if its checkpoint exists;
with none, the table is baselines only and the exit code says so, because SPEC section 3 makes the
baselines the floor the arms must clear, not an afterthought.

Probe 2's held-out genes are chosen from the TRAINING SPLIT ONLY (CLAUDE.md rule 5) and removed
from both arms' inputs, which requires a second tokenization (ADR 021).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scenc import baselines as base
from scenc import prepare as prep
from scenc import probes as pr
from scenc import tokenizer as tok
from scenc.embed import embed_cells, load_checkpoint_model
from scenc.medians import read_medians
from scenc.splits import read_splits
from scenc.train import TokenData
from scenc.trunk import TrunkConfig

EXIT_NO_ARMS = 3


def select_held_out_genes(counts, gene_ids: list[str], train_rows: np.ndarray, n_genes: int,
                          min_frac: float, max_frac: float, seed: int) -> list[str]:
    """Genes detected in min_frac..max_frac of TRAINING cells, sampled with a fixed seed.

    Both bounds matter: a gene expressed almost nowhere gives a near-constant target, and one
    expressed everywhere is predictable from depth alone.
    """
    import scipy.sparse as sp

    X = sp.csc_matrix(counts[train_rows])
    detected = np.diff(X.indptr) / len(train_rows)
    eligible = np.flatnonzero((detected >= min_frac) & (detected <= max_frac))
    if len(eligible) < n_genes:
        raise ValueError(f"only {len(eligible)} genes detected in "
                         f"{min_frac:.0%}-{max_frac:.0%} of training cells, need {n_genes}")
    chosen = np.random.default_rng(seed).choice(eligible, size=n_genes, replace=False)
    return sorted(gene_ids[i] for i in np.sort(chosen))


def magnitude_targets(counts, gene_ids: list[str], held_out: list[str], total_counts: np.ndarray,
                      target_sum: float) -> np.ndarray:
    """(n_cells, n_held_out) log1p depth-normalized expression of the held-out genes."""
    col = {g: i for i, g in enumerate(gene_ids)}
    sub = counts[:, [col[g] for g in held_out]]
    return base.log_normalize(sub, total_counts, target_sum)


def run(cfg: dict, attention_cls=None) -> tuple[int, dict]:
    data_cfg = json.loads(Path(cfg["data_config"]).read_text())
    paths = prep.dataset_paths(data_cfg)
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = prep.load_dataset(data_cfg, paths["h5ad"])
    counts, all_genes = loaded["counts"], loaded["genes"]
    total_counts, labels = loaded["total_counts"], loaded["labels"]
    by_cell = read_splits(paths["splits"])
    splits = np.array([by_cell[c] for c in loaded["cell_ids"]])
    idx = pr.split_masks(splits)

    medians = read_medians(paths["medians"])
    td = tok.GeneTokenDict.load(paths["tokens"] / "token_dictionary.json")
    col = {g: i for i, g in enumerate(all_genes)}
    vocab_cols = [col[g] for g in td.genes]
    vocab_counts = counts[:, vocab_cols]

    hc = cfg["held_out_genes"]
    held_out = select_held_out_genes(vocab_counts, td.genes, idx["train"], hc["n_genes"],
                                     hc["min_detected_frac"], hc["max_detected_frac"],
                                     hc.get("seed", data_cfg["seed"]))
    (out_dir / "held_out_genes.json").write_text(json.dumps(
        {"genes": held_out, "selection": hc, "selected_from": "train split only"}, indent=1) + "\n")
    targets = magnitude_targets(vocab_counts, td.genes, held_out, total_counts,
                                data_cfg["target_sum"])

    report = {"config": cfg, "n_cells": len(splits), "n_held_out_genes": len(held_out),
              "representations": {}}

    lognorm = base.log_normalize(vocab_counts, total_counts, data_cfg["target_sum"])
    reps = {
        f"PCA-{cfg['pca_components']}": base.pca_baseline(
            lognorm, idx["train"], cfg["pca_components"], data_cfg["seed"]),
        f"HVG-{cfg['n_hvg']}+logreg": base.hvg_baseline(lognorm, idx["train"], cfg["n_hvg"]),
    }

    arms_found = []
    for arm, ckpt in cfg.get("checkpoints", {}).items():
        if not ckpt or not Path(ckpt).exists():
            continue
        meta = json.loads((paths["tokens"] / "tokens_meta.json").read_text())
        model = load_checkpoint_model(
            ckpt, arm, len(td), meta["tokenizer"]["seq_len"], meta["tokenizer"]["n_bins"],
            TrunkConfig(**cfg["trunk"]), attention_cls, cfg.get("device", "cpu"))
        exclude = np.zeros(len(td.genes), dtype=bool)
        exclude[[td.genes.index(g) for g in held_out]] = True
        med_arr = np.array([medians[g] for g in td.genes])
        tcfg = tok.TokenizerConfig(**meta["tokenizer"])
        arrays = tok.tokenize_matrix(vocab_counts, total_counts, med_arr, tcfg, exclude=exclude)
        data = TokenData(arrays["arm_a_tokens"], arrays["arm_b_genes"], arrays["arm_b_values"])
        reps[f"arm {arm}"] = embed_cells(model, data, cfg.get("batch_size", 64),
                                         cfg["pooling"], cfg.get("device", "cpu"))
        reps[f"arm {arm} bag-of-genes"] = base.bag_of_genes_baseline(
            model.gene_emb.weight.detach().cpu().numpy(), data.arm_a_tokens, tok.N_SPECIAL)
        arms_found.append(arm)

    for name, X in reps.items():
        report["representations"][name] = {
            "dim": int(X.shape[1]),
            **pr.run_probes(X, labels, splits, targets, total_counts, data_cfg["seed"]),
        }
    report["arms_evaluated"] = arms_found
    (out_dir / "probe_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return (0 if arms_found else EXIT_NO_ARMS), report


def format_table(report: dict) -> str:
    head = f"{'representation':<26}{'dim':>6}{'cell-type F1':>14}{'magnitude r':>13}" \
           f"{'magnitude R2':>14}{'counts r (2nd)':>15}"
    lines = [head, "-" * len(head)]
    for name, r in report["representations"].items():
        lines.append(
            f"{name:<26}{r['dim']:>6}{r['cell_type']['test_macro_f1']:>14.3f}"
            f"{r['magnitude']['test_mean_pearson']:>13.3f}"
            f"{r['magnitude']['test_mean_r2']:>14.3f}"
            f"{r['total_counts']['test_pearson']:>15.3f}"
        )
    lines.append("")
    lines.append(f"Held-out genes: {report['n_held_out_genes']} (removed from both arms' inputs). "
                 "Scores are test split, macro-F1 and mean per-gene Pearson r.")
    lines.append("Pretraining losses are NOT comparable across arms and are not shown "
                 "(CLAUDE.md rule 3).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M6 probes and baselines")
    p.add_argument("config", type=Path)
    args = p.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    code, report = run(cfg)
    print(format_table(report))
    if code == EXIT_NO_ARMS:
        print("\nNo arm checkpoints found: the table above is baselines only. Train the arms "
              "(M4/M5) before reading this as a result.", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
