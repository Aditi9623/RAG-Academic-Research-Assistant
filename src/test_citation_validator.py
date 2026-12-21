import pandas as pd
from src.citation_validator import normalize_doi, validate_citations

def _src(body):
    return chr(91) + "Source: " + body + chr(93)

def test_valid_inline_and_catalog_match():
    ev = [{"paper_id": "P003", "chunk_id": "P003_P1_C1", "page": "1", "doi": "https://doi.org/10.48550/arxiv.2312.10997", "text": "RAG incorporates external databases to improve factual accuracy."}]
    cat = pd.DataFrame([{"paper_number": "3", "doi": "10.48550/arXiv.2312.10997"}])
    chunks = pd.DataFrame([{"chunk_id": "P003_P1_C1", "paper_id": "P003", "page_number": "1"}])
    ans = "- RAG incorporates external databases to improve factual accuracy. " + _src(
        "Survey; Paper ID: P003; Page: 1; Chunk ID: P003_P1_C1; DOI: https://doi.org/10.48550/arxiv.2312.10997"
    )
    res = validate_citations(ans, ev, catalog_df=cat, chunks_df=chunks)
    assert res["summary"]["valid_citations"] == 1
    assert res["summary"]["flagged_citations"] == 0
    assert res["summary"]["lexical_supported_claims"] == 1
    assert "not semantic entailment" in res["summary"]["verification_scope"]

def test_flags_unknown_paper_page_and_doi_mismatch():
    ev = [{"paper_id": "P003", "chunk_id": "P003_P1_C1", "page": "1", "doi": "10.1000/real", "text": "Retrieval improves recall."}]
    ans = (
        "- Claim one. " + _src("X; Paper ID: P003; Page: 9; Chunk ID: P003_P1_C1; DOI: 10.1000/wrong") + "\n"
        "- Claim two. " + _src("Y; Paper ID: P999; Page: 1")
    )
    res = validate_citations(ans, ev)
    assert res["summary"]["flagged_citations"] == 2
    assert any("page_mismatch:9" in i for i in res["issues"])
    assert any("doi_mismatch_evidence" in i for i in res["issues"])
    assert any("unknown_paper_id:P999" in i for i in res["issues"])

def test_resolves_numbered_citations_and_flags_missing():
    ev = [{"paper_id": "P011", "chunk_id": "P011_P4_C1", "page": "4", "text": "Multi-step reasoning needs iterative retrieval."}]
    ans = (
        "- Multi-step reasoning needs iterative retrieval. [1]\n"
        "- Uncited statement here.\n\n"
        "Sources:\n"
        "[1] " + _src("Survey; Paper ID: P011; Page: 4; Chunk ID: P011_P4_C1")
    )
    res = validate_citations(ans, ev)
    assert res["summary"]["valid_citations"] == 1
    assert res["summary"]["missing_citation_claims"] == 1
    assert normalize_doi("https://dx.doi.org/10.1000/ABC/") == "10.1000/abc"


def test_same_chunk_id_multiple_sentences_all_retained():
    ev = [
        {"paper_id": "P003", "chunk_id": "P003_P1_C1", "page": "1", "text": "RAG incorporates knowledge from external databases."},
        {"paper_id": "P003", "chunk_id": "P003_P1_C1", "page": "1", "text": "Retrieval enhances language model factuality."},
    ]
    ans = "- RAG incorporates knowledge from external databases. " + _src("Survey; Paper ID: P003; Page: 1; Chunk ID: P003_P1_C1")
    res = validate_citations(ans, ev)
    assert res["summary"]["valid_citations"] == 1
    assert res["summary"]["lexical_supported_claims"] == 1
