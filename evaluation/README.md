# Evaluation annotation and comparison

`questions_pending.csv` is an initial 20-question bank, split across five paper-supported topics. `prepare_annotation_worksheet.py` pairs each question with each paper in the current scholarly corpus and writes `annotation_worksheet.csv`. Every relevance grade, supporting passage, and citation check starts as `PENDING`; the preparation script does not infer labels.

`verified_queries.csv` contains only three existing questions whose positive P003 evidence is asserted by source-corpus tests and whose cited chunk IDs were checked in `chunks.csv`. The other corpus papers remain unjudged for these questions.

Run the three retrieval configurations with the project environment:

```powershell
.\.venv\Scripts\python.exe evaluation\run_three_systems.py
```

The runner uses identical verified questions, the same chunk corpus, and the same top-50 chunk candidate count for BM25, FAISS semantic retrieval, and FAISS plus CrossEncoder. It writes a timestamped per-query CSV. With incomplete pooled judgments, conventional Precision@5 is unavailable; judged-only precision is reported separately. The current verified sample has three queries and cannot support general performance claims.
