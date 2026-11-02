"""Evaluation metrics for the RAG academic research assistant."""

from time import perf_counter


def precision_at_k(retrieved_ids, relevant_ids, k=5, judged_ids=None):
    """Fraction of top-k retrieved papers that are relevant."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    top_k = retrieved_ids[:k]
    if judged_ids is not None:
        judged = set(judged_ids)
        judged_results = [paper_id for paper_id in top_k if paper_id in judged]
        if not judged_results:
            return None
        relevant = set(relevant_ids)
        return sum(pid in relevant for pid in judged_results) / len(judged_results)
    if not top_k:
        return 0.0
    relevant = set(relevant_ids)
    return sum(pid in relevant for pid in top_k) / len(top_k)


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """Fraction of known relevant papers found in top-k results."""
    relevant = set(relevant_ids)
    if not relevant:
        return None
    return len(set(retrieved_ids[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """Reciprocal rank of the first relevant paper."""
    relevant = set(relevant_ids)
    for rank, paper_id in enumerate(retrieved_ids, start=1):
        if paper_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval_case(
    question, relevant_ids, retrieve_fn, rerank_fn, k=5, judged_ids=None
):
    """Evaluate retrieval and reranking for one question."""
    relevant_ids = set(relevant_ids)
    judged_ids = set(judged_ids) if judged_ids is not None else None
    start = perf_counter()
    candidates = retrieve_fn(question)
    ranked_candidates = rerank_fn(question, candidates)
    latency = perf_counter() - start

    retrieved_ids = []
    for item in ranked_candidates:
        paper_id = str(item.get("paper_id", "")).strip()
        if paper_id and paper_id.lower() != "nan":
            retrieved_ids.append(paper_id)

    retrieved_ids = list(dict.fromkeys(retrieved_ids))

    return {
        "question": question,
        "relevant_paper_ids": ", ".join(sorted(set(relevant_ids))),
        "judged_paper_ids": (
            ", ".join(sorted(set(judged_ids)))
            if judged_ids is not None
            else ""
        ),
        "retrieved_paper_ids": ", ".join(retrieved_ids[:k]),
        "precision_at_k": precision_at_k(
            retrieved_ids, relevant_ids, k, judged_ids=judged_ids
        ),
        "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
        "retrieval_latency_seconds": round(latency, 3),
        "results_found": len(retrieved_ids),
        "judged_retrieved_ids": ", ".join(
            paper_id for paper_id in retrieved_ids[:k]
            if judged_ids is not None and paper_id in set(judged_ids)
        ),
        "precision_definition": (
            "precision among manually judged results in top-k"
            if judged_ids is not None
            else "precision assumes every unlisted result is nonrelevant"
        ),
    }
