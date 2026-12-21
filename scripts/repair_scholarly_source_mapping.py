"""Repair verified source-to-paper mappings in the checked-in research corpus.

This one-time migration separates duplicate arXiv:2501.13880 PDF chunks from
the unrelated P001 Springer and P002 PLOS records, then synchronizes the
paper metadata for ACL DOI 10.18653/v1/2025.findings-emnlp.648.
"""

import csv
import hashlib
import shutil
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "dataset" / "processed"
PAPERS = ROOT / "dataset" / "papers"
QUARANTINE = ROOT / "dataset" / "papers_quarantined"

CHUNKS_PATH = PROCESSED / "chunks.csv"
EMBEDDINGS_PATH = PROCESSED / "embeddings.npy"
INDEX_PATH = PROCESSED / "faiss_index.index"
MAIN_METADATA_PATH = PROCESSED / "papers_metadata.csv"
VERIFIED_METADATA_PATH = PROCESSED / "papers_metadata_verified.csv"
VERIFIED_CHUNKS_PATH = PROCESSED / "chunks_verified.csv"

INSTITUTIONAL = {
    "title": "A RAG-Based Institutional Assistant",
    "authors": "Gustavo Kuratomi, Paulo Pirozelli, Fabio G. Cozman, Sarajane M. Peres",
    "year": "2025",
    "doi": "https://doi.org/10.48550/arXiv.2501.13880",
    "paper_url": "https://arxiv.org/abs/2501.13880",
}
ACL_P011 = {
    "title": "A Survey of RAG-Reasoning Systems in Large Language Models",
    "authors": (
        "Yangning Li, Weizhi Zhang, Yuyao Yang, Wei-Chieh Huang, Yaozu Wu, "
        "Junyu Luo, Yuanchen Bei, Henry Peng Zou, Xiao Luo, Yusheng Zhao, "
        "Chunkit Chan, Yankai Chen, Zhongfen Deng, Yinghui Li, Hai-Tao Zheng, "
        "Dongyuan Li, Renhe Jiang, Ming Zhang, Yangqiu Song, Philip S. Yu"
    ),
    "year": "2025",
    "doi": "https://doi.org/10.18653/v1/2025.findings-emnlp.648",
    "paper_url": "https://aclanthology.org/2025.findings-emnlp.648/",
    "pdf_url": "https://aclanthology.org/2025.findings-emnlp.648.pdf",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream)), next(csv.reader([path.read_text(encoding="utf-8-sig").splitlines()[0]]))


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def update_metadata(path, *, verified=False):
    rows, columns = read_csv(path)
    for row in rows:
        if str(row.get("paper_number", "")).strip() == "11":
            row.update({key: value for key, value in ACL_P011.items() if key in columns})
        if str(row.get("paper_number", "")).strip() == "2":
            row["paper_url"] = (
                "https://journals.plos.org/digitalhealth/article?"
                "id=10.1371/journal.pdig.0000877"
            )
        if not verified and str(row.get("paper_number", "")).strip() in {"1", "2"}:
            row["pdf_file"] = ""
            row["download_status"] = (
                "Local PDF mismatched catalog record; quarantined. No verified PDF mapped."
            )

    if not verified and not any(
        str(row.get("paper_number", "")).strip() == "16" for row in rows
    ):
        rows.append({
            "paper_number": "16",
            **INSTITUTIONAL,
            "open_access": "True",
            "pdf_url": "https://arxiv.org/pdf/2501.13880",
            "relevance_score": "",
            "relevance_category": "",
            "pdf_file": "paper_016.pdf",
            "download_status": "Mapped to official arXiv record during source correction",
        })
    write_csv(path, rows, columns)


def main():
    source_pdf = PAPERS / "paper_002.pdf"
    duplicate_pdf = PAPERS / "paper_001.pdf"
    mapped_pdf = PAPERS / "paper_016.pdf"
    quarantined_pdf = QUARANTINE / "paper_001_duplicate_arxiv_2501.13880.pdf"

    # A correction can complete before a later audit-output step fails. In
    # that case, never repeat the file/index mutation on a subsequent run.
    if mapped_pdf.exists() and quarantined_pdf.exists() and not source_pdf.exists() and not duplicate_pdf.exists():
        update_metadata(MAIN_METADATA_PATH)
        update_metadata(VERIFIED_METADATA_PATH, verified=True)
        print("PDF/chunk remapping is already applied; authoritative catalog URLs synchronized.")
        return

    if not source_pdf.is_file() or not duplicate_pdf.is_file():
        raise FileNotFoundError("Expected misattributed source PDFs were not both found.")
    if mapped_pdf.exists() or quarantined_pdf.exists():
        raise FileExistsError("Migration destination already exists; refusing to overwrite.")

    chunks = pd.read_csv(CHUNKS_PATH, dtype=str, keep_default_na=False)
    embeddings = np.load(EMBEDDINGS_PATH)
    index = faiss.read_index(str(INDEX_PATH))
    if len(chunks) != len(embeddings) or index.ntotal != len(chunks):
        raise ValueError("Chunks, embeddings, and FAISS index are not row-aligned.")
    if index.metric_type != faiss.METRIC_L2:
        raise ValueError("Unexpected FAISS metric; migration only handles IndexFlatL2 artifacts.")

    counts = chunks["paper_id"].value_counts().to_dict()
    if counts.get("P001") != counts.get("P002") or counts.get("P001", 0) != 17:
        raise ValueError(f"Unexpected P001/P002 chunk counts: {counts.get('P001')}/{counts.get('P002')}.")
    existing_new = chunks[chunks["paper_id"] == "P016"]
    if not existing_new.empty:
        raise ValueError("P016 chunks already exist; refusing to duplicate the mapping.")

    # The P002 copy has the more complete arXiv header. Verify the two extracted
    # sets match apart from that first-page fragment before consolidating them.
    one = chunks[chunks["paper_id"] == "P001"].sort_values("chunk_id")
    two = chunks[chunks["paper_id"] == "P002"].sort_values("chunk_id")
    if one["chunk_id"].str.replace("P001", "", regex=False).tolist() != two["chunk_id"].str.replace("P002", "", regex=False).tolist():
        raise ValueError("P001/P002 chunk layouts differ; do not consolidate automatically.")
    similarities = []
    for left_row, right_row in zip(one.itertuples(), two.itertuples()):
        chunk_suffix = left_row.chunk_id.replace("P001", "", 1)
        ratio = __import__("difflib").SequenceMatcher(
            None, left_row.text, right_row.text
        ).ratio()
        if chunk_suffix == "_P1_C2":
            if "2501.13880" not in right_row.text:
                raise ValueError("The retained first-page fragment lacks the arXiv identifier.")
        elif ratio < 0.98:
            raise ValueError(
                f"Duplicate PDF text differs unexpectedly at {chunk_suffix}: {ratio:.3f}."
            )
        similarities.append(ratio)

    old_row_count = len(chunks)
    old_source_hashes = {
        source_pdf.name: sha256(source_pdf),
        duplicate_pdf.name: sha256(duplicate_pdf),
    }
    remove_mask = chunks["paper_id"].eq("P001").to_numpy()
    keep_mask = ~remove_mask
    corrected = chunks.loc[keep_mask].copy().reset_index(drop=True)
    corrected.loc[corrected["paper_id"] == "P002", "paper_id"] = "P016"
    corrected.loc[corrected["paper_id"] == "P016", "file_name"] = mapped_pdf.name
    corrected.loc[corrected["paper_id"] == "P016", "chunk_id"] = (
        corrected.loc[corrected["paper_id"] == "P016", "chunk_id"]
        .str.replace("P002", "P016", regex=False)
    )
    for field, value in INSTITUTIONAL.items():
        corrected.loc[corrected["paper_id"] == "P016", field] = value

    corrected_embeddings = embeddings[keep_mask]
    rebuilt_index = faiss.IndexFlatL2(corrected_embeddings.shape[1])
    rebuilt_index.add(np.asarray(corrected_embeddings, dtype=np.float32))

    QUARANTINE.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source_pdf), str(mapped_pdf))
    shutil.move(str(duplicate_pdf), str(quarantined_pdf))
    write_csv(CHUNKS_PATH, corrected.to_dict("records"), list(corrected.columns))
    np.save(EMBEDDINGS_PATH, corrected_embeddings)
    faiss.write_index(rebuilt_index, str(INDEX_PATH))
    verified_metadata_before, _ = read_csv(VERIFIED_METADATA_PATH)
    old_p011 = next(
        row for row in verified_metadata_before
        if str(row.get("paper_number", "")).strip() == "11"
    )
    update_metadata(MAIN_METADATA_PATH)
    update_metadata(VERIFIED_METADATA_PATH, verified=True)

    verified_chunks = pd.read_csv(VERIFIED_CHUNKS_PATH, dtype=str, keep_default_na=False)
    p011_mask = verified_chunks["paper_id"].eq("P011")
    for field, value in ACL_P011.items():
        if field in verified_chunks.columns:
            verified_chunks.loc[p011_mask, field] = value
    verified_chunks.to_csv(VERIFIED_CHUNKS_PATH, index=False, encoding="utf-8-sig")

    audit_path = PROCESSED / "source_mapping_audit.csv"
    audit_rows = [
        {
            "correction_date": "2026-11-09",
            "record_id": "P001",
            "previous_catalog_identity": "A Human-Centered AI Agent Framework with Large Language Models for Academic Research Tasks",
            "previous_doi": "https://doi.org/10.1007/978-981-95-3343-5_28",
            "observed_pdf_identity": INSTITUTIONAL["title"],
            "observed_pdf_doi": INSTITUTIONAL["doi"],
            "verified_source_url": INSTITUTIONAL["paper_url"],
            "corrected_mapping": "Chunks and paper_002.pdf reassigned to P016; paper_001.pdf duplicate quarantined.",
            "sha256": old_source_hashes[duplicate_pdf.name],
            "notes": "Official arXiv metadata and PDF first-page identity checked; Springer record remains without a mapped local PDF.",
        },
        {
            "correction_date": "2026-11-09",
            "record_id": "P002",
            "previous_catalog_identity": "Retrieval augmented generation for large language models in healthcare: A systematic review",
            "previous_doi": "https://doi.org/10.1371/journal.pdig.0000877",
            "observed_pdf_identity": INSTITUTIONAL["title"],
            "observed_pdf_doi": INSTITUTIONAL["doi"],
            "verified_source_url": "https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000877",
            "corrected_mapping": "Removed 17 mislabeled P002 chunks; PLOS record has no local PDF mapping. Duplicate file preserved in dataset/papers_quarantined/.",
            "sha256": old_source_hashes[source_pdf.name],
            "notes": "Official PLOS DOI/title/authors/date verified. Do not cite arXiv PDF content as PLOS evidence.",
        },
        {
            "correction_date": "2026-11-09",
            "record_id": "P016",
            "previous_catalog_identity": "New corrected source record",
            "previous_doi": "",
            "observed_pdf_identity": INSTITUTIONAL["title"],
            "observed_pdf_doi": INSTITUTIONAL["doi"],
            "verified_source_url": INSTITUTIONAL["paper_url"],
            "corrected_mapping": "Created P016 metadata and mapped the arXiv PDF and 17 chunks; embeddings retained and FAISS index rebuilt from aligned rows.",
            "sha256": sha256(mapped_pdf),
            "notes": "Official arXiv record confirms title, authors, date and DOI.",
        },
        {
            "correction_date": "2026-11-09",
            "record_id": "P011",
            "previous_catalog_identity": f"{old_p011.get('title', '')} | {old_p011.get('authors', '')}",
            "previous_doi": old_p011.get("doi", ""),
            "observed_pdf_identity": "ACL Anthology record 2025.findings-emnlp.648",
            "observed_pdf_doi": ACL_P011["doi"],
            "verified_source_url": ACL_P011["paper_url"],
            "corrected_mapping": "Updated title, author list, year, DOI URL, and publication URL in both metadata catalogs and verified chunk provenance.",
            "sha256": sha256(ROOT / "dataset" / "papers_verified" / "paper_011.pdf"),
            "notes": "Official ACL Anthology metadata used. Downloaded PDF retains an earlier title; content and DOI align with the ACL publication.",
        },
    ]
    write_csv(audit_path, audit_rows, list(audit_rows[0]))

    print(f"Reassigned 17 verified arXiv chunks to P016; removed 17 duplicate P001 rows.")
    print(f"Corpus rows: {old_row_count} -> {len(corrected)}; FAISS vectors: {rebuilt_index.ntotal}.")
    print(f"P016 PDF SHA256: {sha256(mapped_pdf)}")
    print(f"Quarantined duplicate SHA256: {sha256(quarantined_pdf)}")
    print(f"Original PDF SHA256 values: {old_source_hashes}")
    print(f"P011 metadata synchronized to official ACL record: {ACL_P011['paper_url']}")


if __name__ == "__main__":
    main()
