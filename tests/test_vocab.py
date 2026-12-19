import gzip
import zipfile

import pytest

from scenc.vocab import (
    GENES_MEMBER,
    protein_coding_genes,
    read_gene_reference,
    read_vocab,
    write_vocab,
)

ROWS = [
    "ENSG00000000003,TSPAN6,15,4536,protein_coding",
    "ENSG00000000005,TNMD,6,1476,protein_coding",
    "ENSG00000290825,DDX11L2,1,1657,lncRNA",
    "ENSG00000223972,DDX11L1,6,632,transcribed_unprocessed_pseudogene",
    "ENSG00000000003,TSPAN6,15,4536,protein_coding",  # duplicate row
    "ENSG00000000001,FAKE,1,100,protein_coding_like",  # near-miss type must not match
]


def _fake_wheel(path, rows=ROWS):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(GENES_MEMBER, gzip.compress(("\n".join(rows) + "\n").encode()))
    return path


def test_protein_coding_only_sorted_unique(tmp_path):
    rows = read_gene_reference(_fake_wheel(tmp_path / "x.whl"))
    assert protein_coding_genes(rows) == ["ENSG00000000003", "ENSG00000000005"]


def test_malformed_reference_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unexpected gene reference row"):
        read_gene_reference(_fake_wheel(tmp_path / "x.whl", ["ENSG1,A,1,2"]))


def test_vocab_file_roundtrip(tmp_path):
    genes = ["ENSG00000000003", "ENSG00000000005"]
    write_vocab(genes, tmp_path / "v" / "genes.txt")
    assert read_vocab(tmp_path / "v" / "genes.txt") == genes
