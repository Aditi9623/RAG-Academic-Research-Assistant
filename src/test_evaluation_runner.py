import numpy as np
import pandas as pd

from src.evaluation_runner import BM25Okapi, run_three_systems


def test_bm25_prefers_matching_document():
    bm25 = BM25Okapi([
        "retrieval augmented generation uses external evidence",
        "statistics education with an instructional assistant",
    ])
    scores = bm25.scores("retrieval generation evidence")

    assert scores[0] > scores[1]


def test_three_system_runner_uses_same_query_and_keeps_unjudged_precision_unavailable():
    class FakeFaissIndex:
        ntotal = 3

        def search(self, query, k):
            return np.asarray([[0.1, 0.2, 0.3]], dtype=np.float32), np.asarray([[0, 1, 2]])

    class FakeEmbedder:
        def encode(self, questions, convert_to_numpy=True):
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

    class FakeReranker:
        def predict(self, pairs):
            return np.asarray([3.0, 2.0, 1.0], dtype=np.float32)

    chunks = pd.DataFrame({
        "paper_id": ["P1", "P2", "P3"],
        "text": ["retrieval relevant evidence", "other result", "third result"],
    })
    case = {
        "question_id": "T1",
        "topic_stratum": "test",
        "research_question": "retrieval evidence",
        "relevant_paper_ids": "P1",
        "judged_paper_ids": "P1",
        "verification_status": "VERIFIED",
    }

    rows = run_three_systems(
        [case], chunks, FakeFaissIndex(), FakeEmbedder(), FakeReranker(),
        chunk_top_k=3, paper_top_k=3,
    )

    assert [row["system"] for row in rows] == [
        "BM25", "FAISS semantic", "FAISS + Cross-Encoder"
    ]
    assert {row["research_question"] for row in rows} == {"retrieval evidence"}
    assert all(row["precision_at_5"] is None for row in rows)
    assert all(row["judged_precision_at_5"] == 1.0 for row in rows)


def test_four_system_ablation_normalizes_query_and_computes_ndcg():
    from src.evaluation_runner import run_four_system_ablation

    seen_norms = []

    class NormCheckIndex:
        ntotal = 3

        def search(self, query, k):
            seen_norms.append(float(np.linalg.norm(query, axis=1)[0]))
            return np.asarray([[0.1, 0.2, 0.3]], dtype=np.float32), np.asarray([[0, 1, 2]])

    class UnnormalizedEmbedder:
        def encode(self, questions, convert_to_numpy=True):
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    class FakeReranker:
        def predict(self, pairs):
            return np.asarray([1.0, 1.0, 1.0], dtype=np.float32)

    chunks = pd.DataFrame({
        "paper_id": ["P1", "P2", "P3"],
        "text": [
            "Retrieval-Augmented Generation combines external databases with generation.",
            "Unrelated administrative text about budgets.",
            "Short note on other methods.",
        ],
    })
    case = {
        "question_id": "T2",
        "topic_stratum": "test",
        "research_question": "What is Retrieval-Augmented Generation?",
        "relevant_paper_ids": "P1",
        "judged_paper_ids": "P1;P2;P3",
        "relevance_grade": "3",
        "verification_status": "VERIFIED",
    }

    rows = run_four_system_ablation(
        [case], chunks, NormCheckIndex(), UnnormalizedEmbedder(), FakeReranker(),
        chunk_top_k=3, paper_top_k=3,
    )

    assert len(seen_norms) == 1 and abs(seen_norms[0] - 1.0) < 1e-5
    assert [r["system"] for r in rows] == [
        "BM25",
        "FAISS semantic",
        "FAISS + Cross-Encoder",
        "FAISS + Cross-Encoder + Composite",
    ]
    assert rows[0]["retrieved_paper_ids_at_5"] == "P1"
    assert rows[0]["ndcg_at_5"] is None
    assert all(r["ndcg_at_5"] == 1.0 for r in rows[1:])
    assert all("retrieval_seconds" in r and "reranking_seconds" in r for r in rows)
