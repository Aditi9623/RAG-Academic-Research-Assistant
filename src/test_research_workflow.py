from unittest.mock import Mock, patch

import fitz
import numpy as np
import pytest
from src.pdf_processor import extract_text_from_pdf_bytes
from src.paper_drafter import build_research_paper_draft
from src.research_workflow import (
    build_research_corpus,
    compare_papers,
    evaluate_workflow,
    identify_research_gaps,
    paper_id_for_record,
    retrieve_selected_evidence,
    verify_answer_support,
    verify_claim_support,
    verify_metadata_against_crossref,
    verify_paper_metadata,
)


def paper(title, doi, abstract="", openalex_id=""):
    return {
        "title": title,
        "doi": doi,
        "abstract": abstract,
        "authors": "Research Author",
        "year": 2025,
        "url": f"https://doi.org/{doi}",
        "pdf_url": "https://example.org/paper.pdf",
        "openalex_id": openalex_id,
        "source_database": "OpenAlex",
    }


def make_pdf(title, body):
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox((72, 72, 520, 760), title + ". " + body)
    content = document.tobytes()
    document.close()
    return content


def test_pdf_bytes_are_extracted_with_page_numbers():
    pages = extract_text_from_pdf_bytes(make_pdf("Research on RAG", "This paper studies retrieval."))

    assert pages[0]["page_number"] == 1
    assert "Research on RAG" in pages[0]["text"]


def test_pdf_extractor_rejects_non_pdf_bytes():
    with pytest.raises(ValueError, match="not a PDF"):
        extract_text_from_pdf_bytes(b"not a document")


def test_corpus_uses_pdf_bytes_without_writing_and_marks_title_check():
    source = paper("Research on RAG", "10.1000/test", openalex_id="https://openalex.org/W1")
    result = build_research_corpus(
        [source],
        downloader=lambda _: make_pdf("Research on RAG", "This paper studies retrieval and reports limitations."),
    )

    assert result["papers"][0]["content_status"] == "full_text_pdf"
    assert result["papers"][0]["metadata_check"] == "consistent"
    assert result["chunks"][0]["content_type"] == "full_text_pdf"
    assert result["chunks"][0]["paper_id"] == paper_id_for_record(source)


def test_corpus_falls_back_to_labeled_abstract_and_reports_unavailable_paper():
    available = paper(
        "RAG paper",
        "10.1000/abstract",
        "This study evaluates retrieval methods and reports a limitation in recall.",
    )
    missing = paper("Unavailable paper", "10.1000/missing")

    result = build_research_corpus([available, missing], downloader=lambda _: (_ for _ in ()).throw(ValueError("blocked")))

    assert result["papers"][0]["content_status"] == "indexed_abstract"
    assert result["chunks"][0]["page"] == "Abstract"
    assert result["chunks"][0]["content_type"] == "indexed_abstract"
    assert result["papers"][1]["content_status"] == "unavailable"
    assert result["errors"]


def test_mismatched_pdf_is_excluded_and_abstract_remains_labeled():
    source = paper(
        "The PLOS healthcare RAG review",
        "10.1371/journal.pdig.0000877",
        "The abstract describes a systematic review of RAG for healthcare.",
    )
    result = build_research_corpus(
        [source],
        downloader=lambda _: make_pdf(
            "An Institutional Information Assistant",
            "This unrelated document must not be attributed to the supplied article.",
        ),
    )

    assert result["papers"][0]["content_status"] == "indexed_abstract"
    assert result["papers"][0]["metadata_check"] == "title_mismatch_review"
    assert "does not match" in result["papers"][0]["content_error"]
    assert result["chunks"]
    assert all(chunk["content_type"] == "indexed_abstract" for chunk in result["chunks"])
    assert all("unrelated document" not in chunk["text"] for chunk in result["chunks"])


def test_blank_pdf_is_reported_as_unavailable_when_ocr_is_not_configured():
    document = fitz.open()
    document.new_page()
    blank_pdf = document.tobytes()
    document.close()
    source = paper("Scanned RAG paper", "10.1000/scanned", abstract="")

    result = build_research_corpus([source], downloader=lambda _: blank_pdf)

    assert not result["chunks"]
    assert result["papers"][0]["content_status"] == "unavailable"
    assert "OCR is not configured" in result["papers"][0]["content_error"]
    assert any("OCR is not configured" in message for message in result["errors"])


def test_comparison_quotes_only_source_text_and_uses_page_citations():
    source = paper("RAG paper", "10.1000/source", openalex_id="W1")
    corpus = build_research_corpus(
        [source],
        downloader=lambda _: make_pdf(
            "RAG paper",
            "Our objective is to study RAG methods. We evaluate performance on three datasets. "
            "A limitation is that retrieval can return noisy evidence.",
        ),
    )

    comparison = compare_papers(corpus["papers"], corpus["chunks"])[0]

    assert comparison["Objectives"]
    assert comparison["Objectives"][0]["quote"] in corpus["chunks"][0]["text"]
    assert comparison["Objectives"][0]["citation"].startswith("[W1, p. 1]")
    assert comparison["Datasets"][0]["quote"] in corpus["chunks"][0]["text"]
    assert comparison["Limitations"][0]["quote"] in corpus["chunks"][0]["text"]


def test_explicit_gaps_are_separate_from_cross_paper_inferences():
    chunks = [
        {
            "paper_id": "P1", "page": "2", "text":
                "A research gap remains because standardized benchmarks have not been studied.",
        },
        {
            "paper_id": "P1", "page": "4", "text":
                "Retrieval efficiency remains a challenge for complex deployments.",
        },
        {
            "paper_id": "P2", "page": "5", "text":
                "Retrieval efficiency remains difficult for long documents.",
        },
    ]

    result = identify_research_gaps(chunks)

    assert result["explicit_gaps"]
    assert result["explicit_gaps"][0]["evidence"]["paper_id"] == "P1"
    assert any(item["theme"] == "Retrieval efficiency and recall" for item in result["inferred_opportunities"])
    assert all("not an author-stated" not in item["label"] for item in result["explicit_gaps"])


def test_future_directions_are_returned_with_exact_quote_and_page_citation():
    chunks = [{
        "paper_id": "P1",
        "page": "8",
        "chunk_id": "P1_P8_C2",
        "text": "Future research should evaluate retrieval recall across longer academic documents.",
    }]

    result = identify_research_gaps(chunks)

    assert result["future_directions"][0]["quote"] == chunks[0]["text"]
    assert result["future_directions"][0]["citation"] == "[P1, p. 8]"
    assert result["future_directions"][0]["evidence"]["chunk_id"] == "P1_P8_C2"


def test_claim_checker_distinguishes_exact_missing_and_unknown_citations():
    evidence = [{"paper_id": "P1", "text": "The method improves retrieval recall on long documents."}]

    exact = verify_claim_support(
        "The method improves retrieval recall on long documents.", ["P1"], evidence
    )
    missing = verify_claim_support("The method is effective.", [], evidence)
    unknown = verify_claim_support("The method is effective.", ["P9"], evidence)

    assert exact["status"] == "supported (exact text)"
    assert missing["status"] == "unsupported"
    assert unknown["status"] == "unsupported"


def test_answer_checker_distinguishes_exact_source_text_from_cited_paraphrase():
    from src.llm_generator import prepare_evidence

    evidence = [{
        "paper_id": "P1",
        "title": "A paper",
        "page": "2",
        "text": "The method improves retrieval recall on long documents.",
    }]
    label = prepare_evidence(evidence)[0].split("\n", 1)[0]
    exact = verify_answer_support(
        f"Evidence fallback (Qwen output not verified against the selected passages):\n"
        f"The selected evidence supports the following statements:\n"
        f"- {evidence[0]['text']} {label}",
        evidence,
    )
    paraphrase = verify_answer_support(
        f"The method improves recall [1]\nSources:\n[1] {label}",
        evidence,
    )
    unresolved = verify_answer_support("The method improves recall [2]", evidence)

    assert exact["status"] == "exact source text and citation matched"
    assert paraphrase["status"] == "citations resolve; paraphrase semantics uncertain"
    assert unresolved["status"] == "unsupported or citation unresolved"


def test_answer_checker_accepts_only_exact_long_extracts_from_qwen_fallback():
    from src.llm_generator import generate_evidence_summary

    passage = (
        "The study evaluates retrieval recall with cited academic evidence. "
        * 40
    ).strip()
    evidence = [{
        "paper_id": "P1",
        "title": "A paper",
        "page": "2",
        "chunk_id": "P1_P2_C1",
        "text": passage,
    }]
    fallback = (
        "Evidence fallback (Qwen output not verified against the selected passages):\n"
        + generate_evidence_summary("The selected evidence supports these statements", evidence)
    )

    verified = verify_answer_support(fallback, evidence)
    tampered = fallback.replace(
        "- The study evaluates",
        "- Unsupported claim. The study evaluates",
        1,
    )
    rejected = verify_answer_support(tampered, evidence)

    assert verified["status"] == "exact source text and citation matched"
    assert rejected["status"] == "unsupported or citation unresolved"


def test_metadata_verification_does_not_claim_external_validation():
    checks = verify_paper_metadata([
        paper("Complete paper", "10.1000/a"),
        {"title": "Missing authors", "doi": "", "year": None},
    ])

    assert checks[0]["metadata_status"] == "fields present; not independently verified"
    assert checks[1]["metadata_status"] == "incomplete"
    assert checks[1]["doi"] == "Missing"


def test_crossref_metadata_check_flags_mismatches_and_unavailable_dois():
    source = paper("A matched paper title", "10.1000/match")
    mismatch = paper("A different supplied title", "10.1000/wrong")

    def lookup(doi):
        if doi == "10.1000/match":
            return {"doi": doi, "title": "A matched paper title", "year": 2025}
        raise LookupError("not found")

    results = verify_metadata_against_crossref([source, mismatch], lookup=lookup)

    assert results[0]["crossref_status"] == "DOI record and title match; inspect author/year fields"
    assert results[0]["title_overlap"] == 1.0
    assert results[1]["crossref_status"].startswith("verification unavailable")


class FakeEmbedder:
    def encode(self, texts, convert_to_numpy=True):
        vectors = {
            "retrieval recall question": [1.0, 0.0],
            "retrieval improves recall": [0.9, 0.1],
            "privacy question": [0.0, 1.0],
            "privacy limits": [0.1, 0.9],
        }
        if isinstance(texts, str):
            texts = [texts]
        return np.asarray([vectors[text] for text in texts], dtype=np.float32)


def test_selected_paper_retrieval_ranks_relevant_chunk():
    chunks = [
        {"paper_id": "P1", "text": "retrieval improves recall"},
        {"paper_id": "P2", "text": "privacy limits"},
    ]
    result = retrieve_selected_evidence(
        "retrieval recall question", chunks, FakeEmbedder(), top_k=1
    )

    assert result[0]["paper_id"] == "P1"


def test_research_gap_query_recovers_gap_passage_below_generic_semantic_match():
    class GapEmbedder:
        def encode(self, texts, convert_to_numpy=True):
            vectors = {
                "What research gaps remain?": [1.0, 0.0],
                "author-stated research gaps future work unexplored areas open problems limitations unresolved challenges and research opportunities": [0.0, 1.0],
                "A general overview of retrieval augmented generation.": [0.99, 0.01],
                "Future work should investigate underexplored evaluation settings.": [0.0, 1.0],
            }
            return np.asarray([vectors[text] for text in texts], dtype=np.float32)

    chunks = [
        {"paper_id": "P1", "page": "1", "text": "A general overview of retrieval augmented generation."},
        {"paper_id": "P1", "page": "8", "text": "Future work should investigate underexplored evaluation settings."},
    ]
    result = retrieve_selected_evidence("What research gaps remain?", chunks, GapEmbedder(), top_k=1)

    assert result[0]["page"] == "8"
    assert result[0]["gap_signal"] is True


def test_structured_draft_keeps_unsupported_sections_empty_and_traces_quotes():
    source = paper("RAG paper", "10.1000/draft")
    corpus = build_research_corpus(
        [source],
        downloader=lambda _: make_pdf(
            "RAG paper",
            "Our objective is to study retrieval methods. A limitation is that retrieval can be noisy.",
        ),
    )
    comparison = compare_papers(corpus["papers"], corpus["chunks"])
    gaps = identify_research_gaps(corpus["chunks"])

    draft = build_research_paper_draft("RAG and research", comparison, gaps, corpus["papers"])

    assert draft["sections"]["Abstract"] == []
    assert draft["sections"]["Keywords"] == []
    assert draft["sections"]["1. Introduction and objectives"]
    assert draft["references"]
    assert draft["draft_status"].startswith("Evidence-based")


def test_workflow_metrics_report_coverage_without_semantic_quality_claims():
    sources = [paper("P1", "10.1000/1")]
    comparison = [{"paper_id": "x", **{field: [] for field in (
        "Objectives", "Methodology", "Models", "Datasets", "Evaluation metrics", "Findings", "Limitations"
    )}}]
    gaps = {"explicit_gaps": [], "inferred_opportunities": []}
    draft = {"sections": {"Introduction": [], "Abstract": []}}
    metrics = evaluate_workflow(sources, comparison, gaps, draft, [], [])

    assert metrics["selected_paper_coverage"] == 0
    assert metrics["comparison_field_coverage"] == 0
    assert "semantic entailment" in metrics["interpretation"]


def test_search_crossref_uses_shared_metadata_shape():
    from src import academic_search

    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"items": [{
        "title": ["Research about retrieval"],
        "author": [{"given": "A.", "family": "Researcher"}],
        "published-print": {"date-parts": [[2024, 6]]},
        "DOI": "10.1000/test",
        "URL": "https://doi.org/10.1000/test",
        "abstract": "<jats:p>Evaluates retrieval.</jats:p>",
        "link": [{"URL": "https://example.org/paper.pdf", "content-type": "application/pdf"}],
    }]}}
    with patch.object(academic_search.requests, "get", return_value=response):
        records = academic_search.search_crossref_papers("retrieval", max_results=1)

    assert records[0]["title"] == "Research about retrieval"
    assert records[0]["authors"] == "A. Researcher"
    assert records[0]["year"] == 2024
    assert records[0]["doi"] == "https://doi.org/10.1000/test"
    assert records[0]["abstract"] == "Evaluates retrieval."
    assert records[0]["pdf_url"] == "https://example.org/paper.pdf"


def test_multisource_search_keeps_partial_results_and_reports_source_failure():
    from src import academic_search

    record = paper("OpenAlex record", "10.1000/openalex", openalex_id="W1")
    with (
        patch.object(academic_search, "search_academic_papers", return_value=[record]),
        patch.object(
            academic_search,
            "search_crossref_papers",
            side_effect=academic_search.requests.Timeout("Crossref timed out"),
        ),
    ):
        results, errors = academic_search.search_across_sources("retrieval", 3)

    assert len(results) == 1
    assert results[0]["source_database"] == "OpenAlex"
    assert errors and "Crossref" in errors[0]


def test_multisource_search_deduplicates_same_doi():
    from src import academic_search

    openalex_record = paper("Same paper", "10.1000/shared", openalex_id="W1")
    crossref_record = {**openalex_record, "openalex_id": "", "source_database": "Crossref"}
    with (
        patch.object(academic_search, "search_academic_papers", return_value=[openalex_record]),
        patch.object(academic_search, "search_crossref_papers", return_value=[crossref_record]),
    ):
        results, errors = academic_search.search_across_sources("same paper", 5)

    assert not errors
    assert len(results) == 1


def test_multisource_duplicate_merges_crossref_abstract_and_pdf_link():
    from src import academic_search

    openalex_record = {
        **paper("Same paper", "https://doi.org/10.1000/shared", openalex_id="W1"),
        "abstract": "",
        "pdf_url": None,
        "source_database": "OpenAlex",
    }
    crossref_record = {
        **openalex_record,
        "doi": "10.1000/shared",
        "openalex_id": "",
        "abstract": "Crossref indexed abstract.",
        "pdf_url": "https://example.org/open.pdf",
        "source_database": "Crossref",
    }
    with (
        patch.object(academic_search, "search_academic_papers", return_value=[openalex_record]),
        patch.object(academic_search, "search_crossref_papers", return_value=[crossref_record]),
    ):
        results, errors = academic_search.search_across_sources("same paper", 5)

    assert not errors
    assert len(results) == 1
    assert results[0]["abstract"] == "Crossref indexed abstract."
    assert results[0]["pdf_url"] == "https://example.org/open.pdf"
    assert results[0]["openalex_id"] == "W1"
    assert results[0]["source_database"] == "OpenAlex; Crossref"


def test_paper_outline_deduplicates_near_duplicate_passages_per_source():
    from src.paper_drafter import deduplicate_evidence

    passage = (
        "This study evaluates retrieval quality using a carefully assembled "
        "academic benchmark and reports a measurable improvement in citation support."
    )
    near_duplicate = passage.replace("carefully assembled", "carefully curated")
    result = deduplicate_evidence([
        {"paper_id": "P1", "page": 2, "chunk_id": "P1_C1", "text": passage},
        {"paper_id": "P1", "page": 3, "chunk_id": "P1_C2", "text": near_duplicate},
        {"paper_id": "P2", "page": 2, "chunk_id": "P2_C1", "text": passage},
    ])

    assert [item["paper_id"] for item in result] == ["P1", "P2"]


def test_citation_id_and_gap_metrics_are_reported_without_relevance_claims():
    source = paper("P1", "10.1000/metrics", openalex_id="W1")
    paper_id = paper_id_for_record(source)
    evidence = [{"paper_id": paper_id, "text": "Evidence."}]
    explicit_gap = {"evidence": {"paper_id": paper_id}}
    comparison = [{
        field: [{"quote": "Evidence."}]
        for field in (
            "Objectives", "Methodology", "Models", "Datasets",
            "Evaluation metrics", "Findings", "Limitations",
        )
    }]
    draft = {"sections": {"Introduction": ["Evidence."]}}
    gaps = {"explicit_gaps": [explicit_gap], "inferred_opportunities": []}
    claims = [{"text": "Evidence.", "cited_paper_ids": [paper_id]}]

    metrics = evaluate_workflow([source], comparison, gaps, draft, claims, evidence)

    assert metrics["citation_correctness"] == 1
    assert metrics["gap_support_coverage"] == 1
    assert metrics["retrieval_relevance_at_k"] is None
