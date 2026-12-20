"""Data preparation (M0b + M2): download, vocabulary, splits, gene medians, tokens. Config-driven.

    python -m scenc.prepare configs/data.json

Every output goes under `data_dir` (git-ignored). Each step is skipped if its output already
exists, and downloads are verified by size and sha256, so the source atlas is fetched once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from scenc import medians as med
from scenc import splits as spl
from scenc import tokenizer as tok
from scenc import vocab as voc

CENSUS_H5AD_URL = (
    "https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/"
    "cell-census/{release}/h5ads/{dataset_id}.h5ad"
)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Stream url to dest via a .part file. Verifies Content-Length, and sha256 if given."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_sha256 and sha256_file(dest) != expected_sha256:
            raise RuntimeError(f"{dest} exists but its sha256 does not match the config")
        return dest
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        expected_len = int(r.headers.get("Content-Length", -1))
        n = 0
        while b := r.read(1 << 22):
            f.write(b)
            n += len(b)
    if expected_len >= 0 and n != expected_len:
        raise RuntimeError(f"truncated download of {url}: {n} of {expected_len} bytes")
    if expected_sha256 and sha256_file(part) != expected_sha256:
        raise RuntimeError(f"sha256 mismatch for {url}")
    os.replace(part, dest)
    return dest


def raw_counts(adata) -> tuple[sp.csr_matrix, list[str]]:
    """Raw integer counts and their Ensembl gene ids.

    CELLxGENE schema 5: if X holds normalized values, raw counts are in raw.X; otherwise X itself
    is raw. Either way the result must be non-negative integers, or this raises.
    """
    if adata.raw is not None:
        X, genes = adata.raw.X, list(adata.raw.var_names)
    else:
        X, genes = adata.X, list(adata.var_names)
    X = sp.csr_matrix(X)
    data = X.data
    if data.size and (data.min() < 0 or not np.all(np.equal(np.mod(data, 1), 0))):
        raise ValueError("expected raw integer counts, found negative or non-integer values")
    return X, genes


def build_vocab(cfg: dict, data_dir: Path) -> list[str]:
    ref = cfg["gene_reference"]
    out = data_dir / "vocab" / "protein_coding_genes.txt"
    if out.exists():
        return voc.read_vocab(out)
    wheel = download(ref["url"], data_dir / "reference" / Path(ref["url"]).name, ref["sha256"])
    genes = voc.protein_coding_genes(voc.read_gene_reference(wheel, ref["member"]))
    voc.write_vocab(genes, out)
    return genes


def load_dataset(cfg: dict, h5ad: Path) -> dict:
    """Read the h5ad, apply the assay filter, and return raw counts with aligned metadata.

    Shared by prepare and the probe baselines so both see exactly the same cells in the same
    order as the splits and the token arrays.
    """
    import anndata  # imported late: heavy, and not needed for the vocab step

    adata = anndata.read_h5ad(h5ad)
    n_in_file = adata.n_obs
    assays = cfg["dataset"].get("assays")
    if assays:  # docs/decisions/006-single-assay-10x-3prime-v3.md
        unknown = set(assays) - set(adata.obs["assay"].astype(str))
        if unknown:
            raise ValueError(f"assays not present in dataset: {sorted(unknown)}")
        adata = adata[adata.obs["assay"].astype(str).isin(assays)].copy()
    counts, genes = raw_counts(adata)
    return {
        "counts": counts,
        "genes": genes,
        # Depth over every measured gene, before restricting to the vocabulary.
        "total_counts": np.asarray(counts.sum(axis=1)).ravel(),
        "cell_ids": list(adata.obs_names),
        "labels": adata.obs[cfg["label_key"]].astype(str).tolist(),
        "n_cells_in_file": n_in_file,
        "assays_kept": list(assays) if assays else None,
    }


def dataset_paths(cfg: dict) -> dict:
    """Where prepare's outputs live, for consumers such as the probes."""
    data_dir = Path(cfg["data_dir"])
    tissue = data_dir / cfg["dataset"]["name"]
    return {
        "data_dir": data_dir,
        "tissue_dir": tissue,
        "h5ad": data_dir / "raw" / f"{cfg['dataset']['dataset_id']}.h5ad",
        "splits": tissue / "splits" / "splits.tsv",
        "medians": tissue / "gene_medians.json",
        "tokens": tissue / "tokens",
        "vocab": data_dir / "vocab" / "protein_coding_genes.txt",
    }


def run(cfg: dict) -> dict:
    data_dir = Path(cfg["data_dir"])
    ds = cfg["dataset"]
    tissue_dir = data_dir / ds["name"]
    report: dict = {}

    genes = build_vocab(cfg, data_dir)
    report["vocab_size"] = len(genes)

    url = CENSUS_H5AD_URL.format(release=ds["census_release"], dataset_id=ds["dataset_id"])
    h5ad = download(url, data_dir / "raw" / f"{ds['dataset_id']}.h5ad", ds.get("sha256"))
    report["h5ad"] = {"path": str(h5ad), "bytes": h5ad.stat().st_size, "sha256": sha256_file(h5ad)}

    loaded = load_dataset(cfg, h5ad)
    counts, all_genes = loaded["counts"], loaded["genes"]
    total_counts, cell_ids, labels = loaded["total_counts"], loaded["cell_ids"], loaded["labels"]
    report["n_cells_in_file"] = loaded["n_cells_in_file"]
    if loaded["assays_kept"] is not None:
        report["assays_kept"] = loaded["assays_kept"]
    report["n_cells"] = len(cell_ids)
    report["n_labels"] = len(set(labels))

    split_path = tissue_dir / "splits" / "splits.tsv"
    if not split_path.exists():
        assignment = spl.stratified_split(cell_ids, labels, cfg["split_fractions"], cfg["seed"])
        report["splits"] = spl.write_splits(
            split_path, cell_ids, labels, assignment,
            meta={"seed": cfg["seed"], "fractions": cfg["split_fractions"],
                  "label_key": cfg["label_key"], "h5ad_sha256": report["h5ad"]["sha256"]},
        )
    by_cell = spl.read_splits(split_path)
    assignment = [by_cell[c] for c in cell_ids]

    med_path = tissue_dir / "gene_medians.json"
    if not med_path.exists():
        col = {g: i for i, g in enumerate(all_genes)}
        in_data = [g for g in genes if g in col]
        sub = counts[:, [col[g] for g in in_data]]
        medians = med.gene_medians_from_split(
            sub, total_counts, in_data, assignment, cfg["target_sum"]
        )
        med.write_medians(
            medians, med_path,
            meta={"computed_from": "train split only", "target_sum": cfg["target_sum"],
                  "split_sha256": sha256_file(split_path),
                  "vocab_genes": len(genes), "vocab_genes_in_dataset": len(in_data),
                  "genes_with_median": len(medians)},
        )
    stored = json.loads(med_path.read_text())
    if stored["meta"]["split_sha256"] != sha256_file(split_path):
        raise RuntimeError(
            f"{med_path} was computed from a different split file than {split_path}; "
            "delete the medians and rerun so they come from the current training split"
        )
    report["genes_with_median"] = len(stored["medians"])

    report["tokens"] = tokenize_step(
        cfg, tissue_dir, genes, stored["medians"], counts, all_genes, total_counts,
        sha256_file(med_path),
    )
    (tissue_dir / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def tokenize_step(cfg, tissue_dir, vocab, medians, counts, all_genes, total_counts, med_sha):
    """Tokenize every cell (all splits, with train-only medians) for both arms, once."""
    tcfg = tok.TokenizerConfig(
        seq_len=cfg["tokenizer"]["seq_len"], n_bins=cfg["tokenizer"]["n_bins"],
        target_sum=cfg["target_sum"], seed=cfg["seed"],
    )
    out = tissue_dir / "tokens"
    meta_path = out / "tokens_meta.json"
    meta = {"tokenizer": tcfg.to_dict(), "gene_medians_sha256": med_sha, "excluded_genes": []}
    if meta_path.exists():
        stored = json.loads(meta_path.read_text())
        if {k: stored[k] for k in meta} != meta:
            raise RuntimeError(
                f"{out} was built from different medians or tokenizer settings; delete it and rerun"
            )
        return stored["summary"]

    td = tok.GeneTokenDict.from_medians(vocab, medians)
    col = {g: i for i, g in enumerate(all_genes)}
    sub = counts[:, [col[g] for g in td.genes]]
    med_arr = np.array([medians[g] for g in td.genes])
    arrays = tok.tokenize_matrix(sub, total_counts, med_arr, tcfg, out_dir=out)
    td.save(out / "token_dictionary.json")

    lengths = arrays["lengths"]
    expressed = np.diff(sp.csr_matrix(sub).indptr)
    summary = {
        "n_cells": len(lengths),
        "vocab_size_with_specials": len(td),
        "genes_per_cell_median": float(np.median(expressed)),
        "seq_len_median": float(np.median(lengths)),
        "frac_cells_truncated": float(np.mean(expressed > tcfg.seq_len - 1)),
        "frac_expressed_genes_kept": float(np.sum(lengths - 1) / max(1, np.sum(expressed))),
        "cells_with_no_expressed_gene": int(np.sum(lengths == 1)),
    }
    meta_path.write_text(json.dumps({**meta, "summary": summary}, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    args = p.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    report = run(cfg)
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
