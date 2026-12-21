"""Run retrieval systems only on verified, manually supported questions."""

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import rag_pipeline
from src.evaluation_runner import run_three_systems

rag_pipeline.ensure_resources_loaded()


def main():
    query_path = PROJECT_ROOT / "evaluation" / "verified_queries.csv"
    with query_path.open(encoding="utf-8-sig", newline="") as stream:
        cases = [
            row for row in csv.DictReader(stream)
            if row.get("verification_status", "").upper() == "VERIFIED"
        ]
    if not cases:
        raise ValueError("No verified questions are available; no systems were run.")

    rows = run_three_systems(
        cases=cases,
        chunks=rag_pipeline.chunks_df,
        faiss_index=rag_pipeline.index,
        embedding_model=rag_pipeline.embedding_model,
        reranker=rag_pipeline.reranker,
        chunk_top_k=50,
        paper_top_k=5,
    )
    output_dir = PROJECT_ROOT / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = output_dir / f"three_system_comparison_{timestamp}.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Verified query sample size: {len(cases)}")
    print(f"Systems: BM25, FAISS semantic, FAISS + CrossEncoder")
    print(f"Per-query/system result rows: {len(rows)}")
    print(f"Results saved: {output_path}")
    print("Precision@5 is unavailable where top-five judgments are incomplete.")


if __name__ == "__main__":
    main()

