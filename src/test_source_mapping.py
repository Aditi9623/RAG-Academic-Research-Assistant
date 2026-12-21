import csv
from pathlib import Path

import faiss
import fitz
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "dataset" / "processed"


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_corrected_source_mapping_keeps_p016_and_p011_citations_aligned():
    metadata = _rows(PROCESSED / "papers_metadata.csv")
    p001 = next(row for row in metadata if row["paper_number"] == "1")
    p002 = next(row for row in metadata if row["paper_number"] == "2")
    p016 = next(row for row in metadata if row["paper_number"] == "16")

    assert not p001["pdf_file"]
    assert not p002["pdf_file"]
    assert "mismatched" in p002["download_status"].casefold()
    assert p016["title"] == "A RAG-Based Institutional Assistant"
    assert p016["doi"].casefold() == "https://doi.org/10.48550/arxiv.2501.13880"
    assert p016["pdf_file"] == "paper_016.pdf"

    chunks = pd.read_csv(PROCESSED / "chunks.csv", dtype=str, keep_default_na=False)
    assert not chunks["paper_id"].isin(["P001", "P002"]).any()
    p016_chunks = chunks[chunks["paper_id"] == "P016"]
    assert len(p016_chunks) == 17
    assert set(p016_chunks["file_name"]) == {"paper_016.pdf"}
    assert set(p016_chunks["doi"]) == {p016["doi"]}

    pdf = fitz.open(ROOT / "dataset" / "papers" / p016["pdf_file"])
    try:
        assert "A RAG-Based Institutional Assistant" in pdf[0].get_text()
        assert "Gustavo Kuratomi" in pdf[0].get_text()
    finally:
        pdf.close()

    embeddings = np.load(PROCESSED / "embeddings.npy")
    index = faiss.read_index(str(PROCESSED / "faiss_index.index"))
    assert len(chunks) == len(embeddings) == index.ntotal
    assert len(chunks) == 616
    assert "P009" not in set(chunks["paper_id"])


def test_plos_and_acl_catalog_records_match_authoritative_source_corrections():
    metadata = _rows(PROCESSED / "papers_metadata_verified.csv")
    p011 = next(row for row in metadata if row["paper_number"] == "11")
    assert p011["title"] == "A Survey of RAG-Reasoning Systems in Large Language Models"
    assert p011["doi"] == "https://doi.org/10.18653/v1/2025.findings-emnlp.648"
    assert "Yaozu Wu" in p011["authors"]
    assert "Yu-Sian Wu" not in p011["authors"]
    assert p011["paper_url"] == "https://aclanthology.org/2025.findings-emnlp.648/"

    main = _rows(PROCESSED / "papers_metadata.csv")
    p002 = next(row for row in main if row["paper_number"] == "2")
    assert p002["title"] == "Retrieval augmented generation for large language models in healthcare: A systematic review"
    assert p002["doi"] == "https://doi.org/10.1371/journal.pdig.0000877"
    assert p002["paper_url"] == "https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000877"
    assert not p002["pdf_file"]

    verified_p002 = next(row for row in metadata if row["paper_number"] == "2")
    assert verified_p002["paper_url"] == p002["paper_url"]

    audit = _rows(PROCESSED / "source_mapping_audit.csv")
    assert {row["record_id"] for row in audit} >= {"P001", "P002", "P016", "P011"}


def test_reviewed_survey_and_long_context_records_match_verified_ids_and_dois():
    main = _rows(PROCESSED / "papers_metadata.csv")
    verified = _rows(PROCESSED / "papers_metadata_verified.csv")
    p003 = next(row for row in main if row["paper_number"] == "3")
    p011 = next(row for row in verified if row["paper_number"] == "11")
    p012 = next(row for row in verified if row["paper_number"] == "12")

    assert p003["title"] == "Retrieval-Augmented Generation for Large Language Models: A Survey"
    assert p003["authors"].startswith("Yunfan Gao, Yun Xiong")
    assert p003["doi"] == "https://doi.org/10.48550/arxiv.2312.10997"
    assert p012["title"] == "Long Context RAG Performance of Large Language Models"
    assert p012["authors"] == "Quinn Leng, Jacob Portes, Sam Havens, Matei Zaharia, Michael Carbin"
    assert p012["doi"] == "https://doi.org/10.48550/arxiv.2411.03538"

    main_p011 = next(row for row in main if row["paper_number"] == "11")
    assert main_p011["title"] == p011["title"]
    assert main_p011["authors"] == p011["authors"]
    assert main_p011["doi"] == p011["doi"]


def test_q006_q010_suggestions_match_project_catalog_identities():
    main = _rows(PROCESSED / "papers_metadata.csv")
    verified = _rows(PROCESSED / "papers_metadata_verified.csv")
    catalog = {
        f"P{int(row['paper_number']):03d}": row
        for row in main + verified
    }
    suggestions = _rows(ROOT / "evaluation" / "review_batch_Q006-Q010.csv")
    assert len(suggestions) == 17
    for suggestion in suggestions:
        source = catalog[suggestion["paper_id"]]
        assert suggestion["paper_title"] == source["title"]
        assert suggestion["doi"].casefold() == source["doi"].casefold()
        assert suggestion["authors"].split("; ") == source["authors"].split(", ")
        assert suggestion["year"] == source["year"]
        assert suggestion["review_status"] == "PENDING HUMAN REVIEW"


def test_all_active_papers_match_their_pdf_first_page():
    import re
    chunks = pd.read_csv(PROCESSED / "chunks.csv", dtype=str, keep_default_na=False)
    metadata = {f"P{int(r['paper_number']):03d}": r for r in _rows(PROCESSED / "papers_metadata.csv")}
    expected = {"P003", "P008", "P011", "P012", "P013", "P014", "P016", "P017", "P018", "P019"}
    assert set(chunks["paper_id"]) == expected
    for pid in sorted(expected):
        sub, meta = chunks[chunks["paper_id"] == pid], metadata[pid]
        assert meta["download_status"] == "Downloaded"
        assert set(sub["file_name"]) == {meta["pdf_file"]}
        assert set(sub["title"]) == {meta["title"]}
        assert set(sub["doi"]) == {meta["doi"]}
        with fitz.open(str(ROOT / "dataset" / "papers" / meta["pdf_file"])) as doc:
            page1 = doc[0].get_text("text")
        tw = set(re.findall(r"[a-z0-9]+", meta["title"].casefold()))
        pw = set(re.findall(r"[a-z0-9]+", page1[:6000].casefold()))
        assert len(tw & pw) / len(tw) >= 0.72, f"{pid} title mismatch"
