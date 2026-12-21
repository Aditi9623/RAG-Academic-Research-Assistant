"""Run retrieval evaluation for the RAG academic research assistant."""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_pipeline import retrieve_candidates, rerank_candidates
from evaluation_metrics import evaluate_retrieval_case


# Positive IDs below are based on the checked corpus assertions in
# src/test_rag_definition.py. Other retrieved IDs remain unjudged; they are not
# treated as negatives. Expand these labels only after human review.
EVALUATION_CASES = [
    {
        "question": "What is Retrieval-Augmented Generation?",
        "relevant_paper_ids": ["P003"],
        "judged_paper_ids": ["P003"],
    },
    {
        "question": (
            "What research gaps and future research directions are identified "
            "in Retrieval-Augmented Generation literature?"
        ),
        "relevant_paper_ids": ["P003"],
        "judged_paper_ids": ["P003"],
    },
    {
        "question": (
            "What are the challenges and future research opportunities of "
            "combining RAG with long-context language models?"
        ),
        "relevant_paper_ids": ["P003"],
        "judged_paper_ids": ["P003"],
    },
]


def main():
    rows = []

    print("\nRAG RETRIEVAL EVALUATION")
    print("=" * 55)

    for number, case in enumerate(EVALUATION_CASES, start=1):
        question = case["question"]
        relevant_ids = case["relevant_paper_ids"]

        print(f"\n[{number}/{len(EVALUATION_CASES)}] {question}")

        try:
            result = evaluate_retrieval_case(
                question=question,
                relevant_ids=relevant_ids,
                retrieve_fn=retrieve_candidates,
                rerank_fn=rerank_candidates,
                k=5,
                judged_ids=case.get("judged_paper_ids"),
            )
            rows.append(result)

            print("Retrieved papers:", result["retrieved_paper_ids"] or "None")
            print("Results found:", result["results_found"])
            print("Latency (seconds):", result["retrieval_latency_seconds"])

            if relevant_ids:
                print("Conventional Precision@5:", result["precision_at_k"])
                print("Judged-only precision@5:", result["judged_precision_at_k"])
                print("Recall@5:", result["recall_at_k"])
                print("MRR:", result["mrr"])
            else:
                print("Ranking metrics: skipped; relevant IDs not labelled.")

        except Exception as exc:
            print(f"Evaluation failed for this question: {exc}")
            rows.append({
                "question": question,
                "error": str(exc),
            })

    output_dir = PROJECT_ROOT / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_file = output_dir / f"retrieval_evaluation_run_{timestamp}.csv"
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output_file}")

    pd.DataFrame(rows).to_csv(output_file, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 55)
    print("Evaluation run finished.")
    print(f"Results saved to: {output_file}")
    print(
        "Note: labels cover known positive papers only. Judged Precision@5 "
        "uses the manually judged results; Recall@5 and MRR use known positives. "
        "Unjudged papers are not treated as confirmed negatives."
    )


if __name__ == "__main__":
    main()
