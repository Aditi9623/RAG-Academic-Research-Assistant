from src.evaluation_metrics import (
    evaluate_retrieval_case,
    judged_precision_at_k,
    precision_at_k,
)


def test_judged_precision_ignores_unjudged_results_and_reports_no_judged_hit():
    assert judged_precision_at_k(
        ["P1", "P2", "P3"], ["P2"], k=3, judged_ids=["P1", "P2"]
    ) == 0.5
    assert judged_precision_at_k(
        ["P3"], ["P2"], k=3, judged_ids=["P1", "P2"]
    ) is None


def test_conventional_precision_is_unavailable_when_top_k_judgments_are_incomplete():
    assert precision_at_k(
        ["P1", "P2", "P3"], ["P2"], k=3, judged_ids=["P1", "P2"]
    ) is None
    assert precision_at_k(
        ["P1", "P2", "P3"], ["P2"], k=3, judged_ids=["P1", "P2", "P3"]
    ) == 1 / 3


def test_retrieval_case_records_judgments_and_metric_definition():
    result = evaluate_retrieval_case(
        "question",
        ["P2"],
        retrieve_fn=lambda _: [{"paper_id": "P3"}, {"paper_id": "P2"}],
        rerank_fn=lambda _, candidates: candidates,
        k=2,
        judged_ids=["P2"],
    )

    assert result["precision_at_k"] is None
    assert result["judged_precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
    assert result["judged_retrieved_ids"] == "P2"
    assert "unavailable" in result["precision_definition"]
    assert "manually judged" in result["judged_precision_definition"]


def test_ndcg_at_k_honesty_and_ranking():
    import math
    from src.evaluation_metrics import ndcg_at_k

    assert ndcg_at_k(["P1", "P2"], {"P1": 3}, k=2, judged_ids=["P1"]) is None
    assert ndcg_at_k(["P1", "P2"], {"P1": 3, "P2": 0}, k=2, judged_ids=["P1", "P2"]) == 1.0
    swapped = ndcg_at_k(["P2", "P1"], {"P1": 3, "P2": 0}, k=2, judged_ids=["P1", "P2"])
    assert abs(swapped - (1.0 / math.log2(3))) < 1e-5
