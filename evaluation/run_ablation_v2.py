"""Run 4-system retrieval ablation on the verified 10-paper / 616-chunk corpus."""
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import rag_pipeline
from src.evaluation_runner import run_four_system_ablation

ACTIVE_VERIFIED_IDS = {"P003", "P008", "P011", "P012", "P013", "P014", "P016", "P017", "P018", "P019"}


def main():
    rag_pipeline.ensure_resources_loaded()
    chunks_df = rag_pipeline.chunks_df
    active_ids = set(chunks_df["paper_id"].astype(str).str.strip().unique())
    if active_ids != ACTIVE_VERIFIED_IDS:
        raise ValueError(f"Unexpected active paper IDs: {sorted(active_ids)}")

    query_path = PROJECT_ROOT / "evaluation" / "verified_queries.csv"
    with query_path.open(encoding="utf-8-sig", newline="") as f:
        cases = [
            row for row in csv.DictReader(f)
            if row.get("verification_status", "").strip().upper() == "VERIFIED"
        ]
    if not cases:
        raise ValueError("No VERIFIED queries found in evaluation/verified_queries.csv.")

    rows = run_four_system_ablation(
        cases=cases,
        chunks=chunks_df,
        faiss_index=rag_pipeline.index,
        embedding_model=rag_pipeline.embedding_model,
        reranker=rag_pipeline.reranker,
        chunk_top_k=50,
        paper_top_k=5,
    )

    out_dir = PROJECT_ROOT / "evaluation_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_csv = out_dir / f"four_system_ablation_v2_{ts}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    meta_by_pid = {}
    for _, r in chunks_df.drop_duplicates("paper_id").iterrows():
        pid = str(r["paper_id"]).strip()
        meta_by_pid[pid] = {
            "title": str(r.get("title", "")).strip(),
            "doi": str(r.get("doi", "")).strip(),
        }

    pool_map = {}
    case_by_qid = {c["question_id"]: c for c in cases}
    for row in rows:
        qid = row["question_id"]
        sys_name = row["system"]
        for pid in [p.strip() for p in row["retrieved_paper_ids_at_5"].split(";") if p.strip()]:
            if pid not in ACTIVE_VERIFIED_IDS:
                raise ValueError(f"Non-active paper ID leaked into pool: {pid}")
            entry = pool_map.setdefault((qid, pid), set())
            entry.add(sys_name)

    pool_rows = []
    for (qid, pid), systems in sorted(pool_map.items()):
        case = case_by_qid[qid]
        prev_pos = {p.strip() for p in str(case.get("relevant_paper_ids", "")).split(";") if p.strip()}
        note = (
            f"Previously listed positive in verified_queries.csv (grade {case.get('relevance_grade', '')})"
            if pid in prev_pos else ""
        )
        pool_rows.append({
            "question_id": qid,
            "topic_stratum": case.get("topic_stratum", ""),
            "research_question": case.get("research_question", ""),
            "paper_id": pid,
            "title": meta_by_pid[pid]["title"],
            "doi": meta_by_pid[pid]["doi"],
            "retrieved_by": ";".join(sorted(systems)),
            "existing_verified_note": note,
            "relevance_grade": "",
            "reviewer_evidence": "",
            "judgment_status": "PENDING",
        })

    pool_csv = out_dir / "manual_judgment_pool_v2.csv"
    pd.DataFrame(pool_rows).to_csv(pool_csv, index=False, encoding="utf-8-sig")

    print(f"\nCorpus: {len(active_ids)} verified papers | {len(chunks_df)} chunks | FAISS ntotal={rag_pipeline.index.ntotal}")
    print(f"Verified queries run: {len(cases)} | Result rows: {len(rows)}")
    print(f"Saved ablation CSV : {out_csv}")
    print(f"Saved judgment pool: {pool_csv} ({len(pool_rows)} PENDING rows, active IDs only)\n")

    display_cols = [
        "question_id", "system", "retrieved_paper_ids_at_5",
        "precision_at_5", "judged_precision_at_5", "recall_at_5", "mrr", "ndcg_at_5",
        "retrieval_seconds", "reranking_seconds", "latency_seconds",
    ]
    print(pd.DataFrame(rows)[display_cols].to_string(index=False))

    print("\n=== MEAN BY SYSTEM (only non-null entries averaged) ===")
    df = pd.DataFrame(rows)
    summary = df.groupby("system", sort=False)[
        ["precision_at_5", "judged_precision_at_5", "recall_at_5", "mrr", "ndcg_at_5",
         "retrieval_seconds", "reranking_seconds", "latency_seconds"]
    ].mean(numeric_only=True).round(4)
    print(summary.to_string())


if __name__ == "__main__":
    main()
