# 004 - Protein-coding vocabulary from the pinned CELLxGENE GENCODE v44 reference
Date: 2026-12-19
Decision: The vocabulary is every gene_type == protein_coding row (20,070 Ensembl ids) in genes_homo_sapiens.csv.gz from the cellxgene-schema 5.2.3 wheel, pinned by URL and sha256 in configs/data.json.
Why: Tabula Sapiens in census 2025-01-30 was validated against schema 5.2.0, so this is the exact gene reference its ids come from; it is fixed and independent of the corpus (SPEC section 5), and only PyPI is needed to rebuild it.
Alternative rejected: Fetching a GENCODE GTF or Ensembl BioMart list directly (hosts not reachable from this environment, and a different release would silently mismatch the data's ids); the newest cellxgene-schema (GENCODE v48) for the same reason.
