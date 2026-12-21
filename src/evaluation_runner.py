"""Identical-corpus retrieval baselines for manually verified query cases."""

import math
import re
from collections import Counter
from time import perf_counter

import numpy as np

from .evaluation_metrics import (
    judged_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

def _parse_grades(case, relevant):
    raw_dict = case.get("relevance_grades")
    if isinstance(raw_dict, dict):
        return {str(k).strip(): float(v) for k, v in raw_dict.items()}
    raw = str(case.get("relevance_grade", "")).strip()
    if ":" in raw:
        grades = {}
        for part in raw.split(";"):
            if ":" in part:
                pid, g = part.split(":", 1)
                try:
                    grades[pid.strip()] = float(g.strip())
                except ValueError:
                    pass
        return grades
    try:
        default_g = float(raw) if raw else 1.0
    except ValueError:
        default_g = 1.0
    return {pid: default_g for pid in relevant}


def _tokens(text):
    return re.findall(r"[a-z0-9]+", str(text or "").casefold())


class BM25Okapi:
    """Small, dependency-free BM25 Okapi scorer for the project chunk corpus."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = [_tokens(document) for document in documents]
        self.k1 = float(k1)
        self.b = float(b)
        self.lengths = [len(document) for document in self.documents]
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        )
        document_frequency = Counter()
        for document in self.documents:
            document_frequency.update(set(document))
        self.idf = {
            term: math.log(
                1 + (len(self.documents) - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }
        self.term_frequencies = [Counter(document) for document in self.documents]

    def scores(self, query):
        query_terms = _tokens(query)
        scores = np.zeros(len(self.documents), dtype=np.float32)
        if not query_terms or not self.average_length:
            return scores
        for index, frequencies in enumerate(self.term_frequencies):
            length_norm = 1 - self.b + self.b * self.lengths[index] / self.average_length
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency:
                    denominator = frequency + self.k1 * length_norm
                    scores[index] += self.idf.get(term, 0.0) * (
                        frequency * (self.k1 + 1) / denominator
                    )
        return scores


def _paper_ranking(chunks, chunk_hits, top_k):
    """Collapse ranked chunk hits to first-seen unique source paper IDs."""
    paper_ids = []
    seen = set()
    for chunk_index, _score in chunk_hits:
        if chunk_index < 0 or chunk_index >= len(chunks):
            continue
        paper_id = str(chunks.iloc[chunk_index].get("paper_id", "")).strip()
        if not paper_id or paper_id.casefold() in {"nan", "none"} or paper_id in seen:
            continue
        seen.add(paper_id)
        paper_ids.append(paper_id)
        if len(paper_ids) >= top_k:
            break
    return paper_ids


def _ranked_top(scores, limit):
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    candidates = [
        (index, float(score))
        for index, score in enumerate(scores)
        if np.isfinite(score) and score > 0
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[:limit]


def run_three_systems(
    cases,
    chunks,
    faiss_index,
    embedding_model,
    reranker,
    chunk_top_k=50,
    paper_top_k=5,
    include_composite=False,
):
    """Run BM25, semantic FAISS, and FAISS+CrossEncoder on identical cases.

    Judgments are read only from each supplied case. Unjudged papers are never
    treated as negatives for conventional Precision@k.
    """
    if not cases:
        raise ValueError("At least one verified evaluation case is required.")
    if chunks.empty or "text" not in chunks.columns or "paper_id" not in chunks.columns:
        raise ValueError("Chunk corpus must include non-empty text and paper_id columns.")
    if int(faiss_index.ntotal) != len(chunks):
        raise ValueError(
            f"FAISS has {faiss_index.ntotal} vectors but the chunk corpus has {len(chunks)} rows."
        )

    corpus_texts = chunks["text"].fillna("").astype(str).tolist()
    bm25 = BM25Okapi(corpus_texts)
    output = []

    for case in cases:
        question = str(case["research_question"]).strip()
        if not question:
            raise ValueError(f"Question {case.get('question_id', '')} is empty.")
        relevant = [value.strip() for value in str(case.get("relevant_paper_ids", "")).split(";") if value.strip()]
        judged = [value.strip() for value in str(case.get("judged_paper_ids", "")).split(";") if value.strip()]
        grades = _parse_grades(case, relevant)

        start = perf_counter()
        bm25_hits = _ranked_top(bm25.scores(question), chunk_top_k)
        bm25_ids = _paper_ranking(chunks, bm25_hits, paper_top_k)
        bm25_seconds = perf_counter() - start

        start = perf_counter()
        query_vector = np.asarray(
            embedding_model.encode([question], convert_to_numpy=True), dtype=np.float32
        )
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError(f"Unexpected query embedding shape: {query_vector.shape}")
        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding contains non-finite values.")
        q_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
        if q_norm[0, 0] > 0:
            query_vector = query_vector / q_norm
        search_k = min(chunk_top_k, int(faiss_index.ntotal))
        distances, indices = faiss_index.search(query_vector, search_k)
        semantic_hits = [
            (int(index), -float(distance))
            for index, distance in zip(indices[0], distances[0])
            if 0 <= int(index) < len(chunks)
        ]
        semantic_ids = _paper_ranking(chunks, semantic_hits, paper_top_k)
        semantic_seconds = perf_counter() - start

        start = perf_counter()
        cross_scores = np.asarray(
            reranker.predict([
                [question, corpus_texts[index]] for index, _score in semantic_hits
            ]),
            dtype=np.float32,
        ).reshape(-1)
        reranked_hits = sorted(
            zip((index for index, _score in semantic_hits), cross_scores.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        reranked_ids = _paper_ranking(chunks, reranked_hits, paper_top_k)
        reranked_seconds = perf_counter() - start

        runs = [
            ("BM25", bm25_ids, bm25_seconds, 0.0, len(bm25_hits)),
            ("FAISS semantic", semantic_ids, semantic_seconds, 0.0, len(semantic_hits)),
            ("FAISS + Cross-Encoder", reranked_ids, semantic_seconds, reranked_seconds, len(semantic_hits)),
        ]
        if include_composite:
            from .llm_generator import question_type as _qtype_fn
            from .rag_pipeline import (
                definition_score as _def_fn,
                intent_score as _intent_fn,
                is_unhelpful_chunk as _unhelpful_fn,
                lexical_relevance as _lex_fn,
                query_terms as _qterms_fn,
            )
            c_start = perf_counter()
            qtype = _qtype_fn(question)
            terms = _qterms_fn(question, qtype)
            comp_hits = []
            for (idx, _s), cscore in zip(semantic_hits, cross_scores.tolist()):
                txt = corpus_texts[idx]
                if _unhelpful_fn(txt):
                    continue
                l_sc = _lex_fn(txt, terms)
                i_sc = _intent_fn(txt, qtype, question)
                d_sc = _def_fn(txt, question) if qtype == "DEFINITION" else 0
                comp_hits.append((idx, float(cscore) + 0.12 * l_sc + 0.8 * i_sc + 1.5 * d_sc))
            if not comp_hits:
                comp_hits = reranked_hits
            else:
                comp_hits.sort(key=lambda item: item[1], reverse=True)
            comp_ids = _paper_ranking(chunks, comp_hits, paper_top_k)
            comp_extra = perf_counter() - c_start
            runs.append(("FAISS + Cross-Encoder + Composite", comp_ids, semantic_seconds, reranked_seconds + comp_extra, len(comp_hits)))

        for system, retrieved, ret_s, rerank_s, cand_n in runs:
            output.append({
                "question_id": case.get("question_id", ""),
                "topic_stratum": case.get("topic_stratum", ""),
                "research_question": question,
                "verification_status": case.get("verification_status", ""),
                "system": system,
                "relevant_paper_ids": ";".join(relevant),
                "judged_paper_ids": ";".join(judged),
                "retrieved_paper_ids_at_5": ";".join(retrieved),
                "precision_at_5": precision_at_k(retrieved, relevant, paper_top_k, judged_ids=judged),
                "judged_precision_at_5": judged_precision_at_k(retrieved, relevant, paper_top_k, judged_ids=judged),
                "recall_at_5": recall_at_k(retrieved, relevant, paper_top_k),
                "mrr": reciprocal_rank(retrieved, relevant),
                "ndcg_at_5": ndcg_at_k(retrieved, grades, k=paper_top_k, judged_ids=judged),
                "retrieval_seconds": round(ret_s, 4),
                "reranking_seconds": round(rerank_s, 4),
                "latency_seconds": round(ret_s + rerank_s, 4),
                "chunk_candidate_count": cand_n,
                "judgment_note": "Only listed papers are judged; unlisted papers are unjudged, not negatives.",
            })

    return output


def run_four_system_ablation(
    cases, chunks, faiss_index, embedding_model, reranker, chunk_top_k=50, paper_top_k=5
):
    """Compare BM25, normalized FAISS, FAISS+CE, and FAISS+CE+Composite on identical cases."""
    return run_three_systems(
        cases=cases,
        chunks=chunks,
        faiss_index=faiss_index,
        embedding_model=embedding_model,
        reranker=reranker,
        chunk_top_k=chunk_top_k,
        paper_top_k=paper_top_k,
        include_composite=True,
    )
