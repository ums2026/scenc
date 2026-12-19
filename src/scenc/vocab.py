"""Fixed, dataset-independent gene vocabulary: protein-coding genes by Ensembl ID.

The list comes from the GENCODE gene reference that CELLxGENE validates every dataset against,
shipped inside the `cellxgene-schema` wheel on PyPI. The wheel is pinned by version and sha256 in
the data config, so the vocabulary is a function of that file alone and never of the corpus.
See docs/decisions/004-gene-vocabulary-source.md.

This module only defines *which genes* exist. Token ids, and special tokens such as <pad>, <mask>
and <cls>, belong to the tokenizers (M2).
"""

from __future__ import annotations

import csv
import gzip
import io
import zipfile
from pathlib import Path

GENES_MEMBER = "cellxgene_schema/gencode_files/genes_homo_sapiens.csv.gz"
# Columns of genes_homo_sapiens.csv.gz (no header row).
_COLUMNS = ("gene_id", "gene_name", "gene_version", "gene_length", "gene_type")


def read_gene_reference(wheel_path: str | Path, member: str = GENES_MEMBER) -> list[dict]:
    """Read the gene reference table out of a cellxgene-schema wheel, without installing it."""
    with zipfile.ZipFile(wheel_path) as z:
        raw = gzip.decompress(z.read(member)).decode("utf-8")
    rows = []
    for rec in csv.reader(io.StringIO(raw)):
        if len(rec) != len(_COLUMNS):
            raise ValueError(f"unexpected gene reference row (want {len(_COLUMNS)} fields): {rec}")
        rows.append(dict(zip(_COLUMNS, rec)))
    return rows


def protein_coding_genes(rows: list[dict]) -> list[str]:
    """Sorted, unique Ensembl gene ids whose gene_type is exactly 'protein_coding'."""
    ids = {r["gene_id"] for r in rows if r["gene_type"] == "protein_coding"}
    bad = [g for g in ids if not g.startswith("ENSG")]
    if bad:
        raise ValueError(f"non-Ensembl human gene ids in reference: {bad[:5]}")
    return sorted(ids)


def write_vocab(genes: list[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(genes) + "\n")


def read_vocab(path: str | Path) -> list[str]:
    genes = Path(path).read_text().split()
    if len(genes) != len(set(genes)):
        raise ValueError(f"duplicate genes in vocabulary file {path}")
    return genes
