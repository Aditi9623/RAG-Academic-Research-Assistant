from src.evaluation_metrics import evaluate_retrieval_case, precision_at_k


def test_judged_precision_ignores_unjudged_results_and_reports_no_judged_hit():
    assert precision_at_k(
        ["P1", "P2", "P3"], ["P2"], k=3, judged_ids=["P1", "P2"]
    ) == 0.5
    assert precision_at_k(
        ["P3"], ["P2"], k=3, judged_ids=["P1", "P2"]
    ) is None


def test_retrieval_case_records_judgments_and_metric_definition():
    result = evaluate_retrieval_case(
        "question",
        ["P2"],
        retrieve_fn=lambda _: [{"paper_id": "P3"}, {"paper_id": "P2"}],
        rerank_fn=lambda _, candidates: candidates,
        k=2,
        judged_ids=["P2"],
    )

    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
    assert result["judged_retrieved_ids"] == "P2"
    assert "manually judged" in result["precision_definition"]
