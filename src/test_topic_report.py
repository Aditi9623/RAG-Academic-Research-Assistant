from src.topic_report import build_topic_research_report


def test_report_has_required_sections_provenance_and_review_labeled_questions():
    analysis = {
        "topic": "RAG academic assistants",
        "papers": [{
            "title": "A RAG study",
            "authors": "A. Author",
            "year": 2025,
            "doi": "https://doi.org/10.1000/example",
            "content_status": "indexed_abstract",
            "openalex_id": "W1",
        }],
        "chunks": [{"paper_id": "W1", "page": "Abstract"}],
        "answer": "The selected abstract reports a retrieval assistant. [Source: A RAG study]",
        "answer_support": {"reason": "Source label resolved."},
        "comparison": [{
            "title": "A RAG study",
            "paper_id": "W1",
            "content_type": "indexed_abstract",
            "Methodology": [{"quote": "The study evaluates retrieval.", "citation": "[W1, Abstract]"}],
        }],
        "gaps": {
            "explicit_gaps": [],
            "future_directions": [{
                "quote": "Future research should evaluate evidence recall.",
                "citation": "[W1, Abstract]",
            }],
            "inferred_opportunities": [],
        },
        "draft": {"sections": {"Introduction": ["> \"The study evaluates retrieval.\" [W1, Abstract]"], "Conclusion": []}},
    }

    report = build_topic_research_report(analysis)

    for heading in (
        "Research overview and literature synthesis",
        "Relevant academic papers",
        "Paper-wise comparison",
        "Research gaps reported by authors",
        "Author-stated future directions",
        "Research questions for researcher review",
        "Suggested research paper outline",
        "References",
    ):
        assert heading in report
    assert "indexed_abstract" in report
    assert "System-proposed question (not an author-stated question)" in report
    assert "https://doi.org/10.1000/example" in report
