from evidence_answer import test_evidence_answer


def test_evidence_answer_returns_relevant_evidence():
    question = "What are the main limitations of Retrieval-Augmented Generation?"

    evidence = [
        {
            "paper_id": "P001",
            "page_number": 10,
            "chunk_id": "test_001",
            "text": (
                "A single retrieval step may be insufficient for complex "
                "multi-step reasoning tasks. Repeated retrieval may increase "
                "the computational cost and introduce irrelevant information."
            ),
        }
    ]

    result = test_evidence_answer(question, evidence)

    assert result
    assert any("P001" == item["paper_id"] for item in result)
    assert any(item["page_number"] == 10 for item in result)
    assert all(item["text"].strip() for item in result)


def test_evidence_answer_returns_empty_for_no_evidence():
    question = "What are the main limitations of Retrieval-Augmented Generation?"

    assert test_evidence_answer(question, []) == []
