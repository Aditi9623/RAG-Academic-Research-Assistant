"""Evidence-first analysis helpers for papers selected from scholarly search."""

import re

import faiss
import numpy as np

from .chunker import create_chunks
from .paper_collector import download_pdf_bytes
from .pdf_processor import extract_text_from_pdf_bytes
from .text_cleaner import clean_text


FIELDS = {
    "Objectives": ("aim", "objective", "purpose", "investigate", "we propose", "this paper presents"),
    "Methodology": ("method", "approach", "framework", "we conduct", "we use", "we evaluate", "architecture", "workflow"),
    "Models": ("model", "llm", "language model", "encoder", "decoder", "gpt", "t5", "bert", "qwen", "llama"),
    "Datasets": ("dataset", "benchmark", "corpus", "test set", "evaluation set"),
    "Evaluation metrics": ("metric", "accuracy", "precision", "recall", "f1", "mrr", "ndcg", "hit rate", "faithfulness"),
    "Findings": ("results show", "we find", "we found", "our findings", "demonstrate", "outperform", "improve", "performance"),
    "Limitations": ("limitation", "challenge", "however", "remains unclear", "uncertain", "difficult", "noise", "constraint", "future work"),
}

EXPLICIT_GAP = re.compile(
    r"\b(research gap|gap in (?:the )?(?:literature|research)|underexplored|unexplored|"
    r"lack of (?:a )?(?:(?:standardized|comprehensive|systematic) )*(?:benchmark|evaluation|evidence|framework|metric)|"
    r"remains un(?:clear|explored|solved)|has not been (?:studied|investigated|addressed)|"
    r"few studies|little research|future research (?:is )?needed)\b",
    re.IGNORECASE,
)
AUTHOR_FUTURE_DIRECTION = re.compile(
    r"\b(?:future (?:work|research|directions?|trends?|studies)|"
    r"further research|future investigations?|"
    r"should be explored|merits further investigation|"
    r"warrants? further (?:study|research|investigation)|"
    r"remain(?:s)? to be investigated|"
    r"needs? further (?:study|research|evaluation)|"
    r"an area for future (?:work|research|investigation))\b",
    re.IGNORECASE,
)

OPPORTUNITY_THEMES = {
    "Evaluation and benchmarks": re.compile(r"\b(evaluation|benchmark|metric|assessment)\w*\b", re.I),
    "Retrieval efficiency and recall": re.compile(r"\b(retrieval efficiency|retrieval latency|document recall|retrieval cost|retrieval speed)\b", re.I),
    "Robustness to noisy or conflicting evidence": re.compile(r"\b(noise|noisy|contradictory|robustness|robust)\w*\b", re.I),
    "Security and privacy": re.compile(r"\b(security|privacy|prompt injection|data leakage)\b", re.I),
    "Long-context behavior": re.compile(r"\b(long.context|context length|context window)\b", re.I),
    "Reasoning and multi-step retrieval": re.compile(r"\b(reasoning|multi.step|iterative retrieval)\b", re.I),
}


def _source_id(paper):
    raw = str(paper.get("openalex_id") or paper.get("doi") or paper.get("url") or paper.get("title") or "paper")
    return re.sub(r"[^A-Za-z0-9]+", "-", raw).strip("-")[-48:] or "paper"


def paper_id_for_record(paper):
    """Stable in-session source identifier for a discovered record."""
    return _source_id(paper)


def _citation_label(paper_id, page):
    page = str(page)
    location = f"p. {page}" if page.isdigit() else page
    return f"[{paper_id}, {location}]"


def _metadata(paper, paper_id, page, chunk_id, text, content_type, metadata_check="uncertain"):
    return {
        "paper_id": paper_id,
        "title": clean_text(paper.get("title", "")) or "Title unavailable",
        "authors": clean_text(paper.get("authors", "")),
        "year": str(paper.get("year") or ""),
        "doi": clean_text(paper.get("doi", "")),
        "paper_url": clean_text(paper.get("url", "")),
        "source_database": clean_text(paper.get("source_database", "")),
        "page": str(page),
        "chunk_id": chunk_id,
        "text": text,
        "content_type": content_type,
        "metadata_check": metadata_check,
    }


def _title_match(title, page_text):
    title_terms = set(re.findall(r"[a-z0-9]+", title.casefold()))
    page_terms = set(re.findall(r"[a-z0-9]+", page_text[:5000].casefold()))
    if len(title_terms) < 3 or not page_terms:
        return "uncertain"
    overlap = len(title_terms & page_terms) / len(title_terms)
    # Compare term overlap only. SequenceMatcher against an entire first page
    # can report a misleadingly high ratio because the page is much longer
    # than the title and may contain unrelated boilerplate or body text.
    return "consistent" if overlap >= 0.72 else "title_mismatch_review"


def build_research_corpus(papers, downloader=None):
    """Fetch selected papers; a bad record is skipped, never fatal."""
    try:
        return _build_research_corpus_inner(papers, downloader=downloader)
    except Exception:
        # Last-resort per-paper isolation: retry paper by paper.
        merged = {"papers": [], "chunks": [], "errors": []}
        for _paper in papers or []:
            try:
                _part = _build_research_corpus_inner([_paper], downloader=downloader)
                merged["papers"].extend(_part["papers"])
                merged["chunks"].extend(_part["chunks"])
                merged["errors"].extend(_part["errors"])
            except Exception as _err:
                _title = clean_text((_paper or {}).get("title")) or "Untitled paper"
                merged["errors"].append(f"{_title}: skipped during analysis ({_err}).")
                _item = dict(_paper) if isinstance(_paper, dict) else {}
                _item["content_status"] = "unavailable"
                _item["content_error"] = str(_err)
                merged["papers"].append(_item)
        return merged


def _build_research_corpus_inner(papers, downloader=None):
    """Fetch selected OA PDFs in memory; fall back to explicitly marked abstracts."""
    downloader = downloader or download_pdf_bytes
    chunks = []
    processed = []
    errors = []
    for paper in papers or []:
        item = dict(paper) if isinstance(paper, dict) else {}
        for _field in ("title", "authors", "doi", "url", "pdf_url", "abstract", "source_database", "openalex_id"):
            if _field in item:
                item[_field] = clean_text(item.get(_field))
        paper_id = _source_id(item)
        title = clean_text(item.get("title", ""))
        pages = []
        content_type = "abstract"
        pdf_error = ""
        if item.get("pdf_url"):
            try:
                pdf = downloader(item["pdf_url"])
                pages = extract_text_from_pdf_bytes(pdf) or []
                if pages and any(clean_text((page or {}).get("text")) for page in pages):
                    pdf_check = _title_match(title, clean_text((pages[0] or {}).get("text")))
                    if pdf_check == "title_mismatch_review":
                        pdf_error = (
                            "Downloaded PDF title does not match the scholarly record; "
                            "full-text evidence was excluded pending source verification."
                        )
                        pages = []
                    else:
                        content_type = "full_text_pdf"
                else:
                    pages = []
                    pdf_error = "The PDF contained no extractable text; OCR is not configured."
            except Exception as error:
                pdf_error = str(error)
        if not pages:
            abstract = clean_text(item.get("abstract", ""))
            if abstract:
                pages = [{"page_number": "Abstract", "text": abstract}]
                content_type = "indexed_abstract"
            elif item.get("pdf_url"):
                errors.append(f"{title}: PDF unavailable ({pdf_error}); no indexed abstract to use.")
                item["content_status"] = "unavailable"
                item["content_error"] = pdf_error
                processed.append(item)
                continue
            else:
                errors.append(f"{title}: no PDF URL or indexed abstract was returned.")
                item["content_status"] = "unavailable"
                processed.append(item)
                continue
        check = _title_match(title, clean_text((pages[0] or {}).get("text"))) if content_type == "full_text_pdf" else "metadata_only"
        for page in pages:
            text = clean_text(page.get("text", ""))
            if not text:
                continue
            for number, chunk in enumerate(create_chunks(text, 500, 100), start=1):
                page_label = (page or {}).get("page_number", "Abstract")
                chunks.append(_metadata(
                    item, paper_id, page_label,
                    f"{paper_id}_P{page_label}_C{number}", chunk,
                    content_type, check,
                ))
        item["content_status"] = content_type
        item["metadata_check"] = (
            "title_mismatch_review" if "title does not match" in pdf_error else check
        )
        item["content_error"] = pdf_error
        processed.append(item)
    return {"papers": processed, "chunks": chunks, "errors": errors}


def retrieve_selected_evidence(question, chunks, embedder, reranker=None, top_k=8):
    """Retrieve selected-paper passages with an in-memory FAISS cosine index."""
    question = clean_text(question)
    if not question or not chunks:
        return []
    texts = [clean_text(item.get("text")) for item in chunks]
    vectors = np.asarray(embedder.encode(texts, convert_to_numpy=True), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0:
        raise ValueError(
            f"Chunk embeddings must have shape (number of chunks, dimension); got {vectors.shape}."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Chunk embeddings contain non-finite values.")
    vector_norms = np.linalg.norm(vectors, axis=1)
    valid_vectors = vector_norms > 0
    if not valid_vectors.any():
        return []
    normalized_vectors = vectors[valid_vectors].copy()
    faiss.normalize_L2(normalized_vectors)
    valid_indexes = np.flatnonzero(valid_vectors)
    vector_index = faiss.IndexFlatIP(normalized_vectors.shape[1])
    vector_index.add(normalized_vectors)
    gap_query = bool(re.search(
        r"\b(?:research gaps?|gaps?|limitations?|challenges?|future (?:work|research|direction)|"
        r"open problem|unresolved|"
        r"underexplored|unexplored|research opportunity)\b",
        question,
        re.IGNORECASE,
    ))
    query_texts = [question]
    if gap_query:
        query_texts.append(
            "author-stated research gaps future work unexplored areas open problems "
            "limitations unresolved challenges and research opportunities"
        )
    queries = np.asarray(embedder.encode(query_texts, convert_to_numpy=True), dtype=np.float32)
    if queries.ndim != 2 or queries.shape[1] != normalized_vectors.shape[1]:
        raise ValueError(
            f"Query embedding dimension {queries.shape} does not match chunk dimension "
            f"{normalized_vectors.shape[1]}."
        )
    if not np.isfinite(queries).all():
        raise ValueError("Query embeddings contain non-finite values.")
    normalized_queries = queries.copy()
    query_norms = np.linalg.norm(normalized_queries, axis=1)
    valid_queries = query_norms > 0
    if not valid_queries.any():
        return []
    normalized_queries = normalized_queries[valid_queries]
    faiss.normalize_L2(normalized_queries)
    search_k = min(30, int(vector_index.ntotal))
    distances, indexes = vector_index.search(normalized_queries, search_k)
    scores = np.full(len(chunks), -np.inf, dtype=np.float32)
    candidate_set = set()
    for row_indexes, row_scores in zip(indexes, distances):
        for local_index, score in zip(row_indexes, row_scores):
            if local_index < 0:
                continue
            original_index = int(valid_indexes[int(local_index)])
            scores[original_index] = max(scores[original_index], float(score))
            candidate_set.add(original_index)
    if gap_query:
        gap_passage = re.compile(
            r"\b(?:research gap|future (?:work|research|direction)|open problem|"
            r"unresolved|underexplored|unexplored|limitation|challenge|"
            r"remain(?:s)? (?:unclear|unexplored|unaddressed)|lack of)\b",
            re.IGNORECASE,
        )
        lexical = sorted(
            (index for index, item in enumerate(chunks) if gap_passage.search(clean_text(item.get("text")))),
            key=lambda index: scores[index],
            reverse=True,
        )[:30]
        candidate_set.update(lexical[:30])
    candidate_indexes = sorted(candidate_set, key=lambda index: scores[index], reverse=True)
    candidates = [dict(chunks[index], retrieval_score=float(scores[index])) for index in candidate_indexes]
    if reranker is not None and candidates:
        rerank_query = question
        if gap_query:
            rerank_query += " Focus on explicitly stated gaps, future work, limitations, unresolved challenges, and unaddressed areas."
        ranking = np.asarray(reranker.predict([[rerank_query, item["text"]] for item in candidates]), dtype=float).reshape(-1)
        for item, score in zip(candidates, ranking):
            item["rerank_score"] = float(score)
        if gap_query:
            for item in candidates:
                item["gap_signal"] = bool(gap_passage.search(clean_text(item.get("text"))))
            candidates.sort(key=lambda item: (item["gap_signal"], item["rerank_score"]), reverse=True)
        else:
            candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
    else:
        if gap_query:
            for item in candidates:
                item["gap_signal"] = bool(gap_passage.search(clean_text(item.get("text"))))
            candidates.sort(key=lambda item: (item["gap_signal"], item["retrieval_score"]), reverse=True)
        else:
            candidates.sort(key=lambda item: item["retrieval_score"], reverse=True)
    return candidates[:top_k]


def _sentences(text):
    text = clean_text(text)
    if not text:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(part.strip()) >= 35]


def compare_papers(papers, chunks, max_quotes_per_field=2):
    """Return a field-by-paper comparison made only of quoted source sentences."""
    table = []
    for paper in papers:
        paper_id = _source_id(paper)
        row = {"paper_id": paper_id, "title": paper.get("title", "Title unavailable"), "content_type": paper.get("content_status", "unavailable")}
        source_chunks = [chunk for chunk in chunks if chunk["paper_id"] == paper_id]
        for field, keywords in FIELDS.items():
            candidates = []
            for chunk in source_chunks:
                for sentence in _sentences((chunk or {}).get("text")):
                    score = sum(1 for keyword in keywords if keyword in sentence.casefold())
                    if score:
                        candidates.append((score, sentence, chunk))
            candidates.sort(key=lambda entry: (entry[0], len(entry[1])), reverse=True)
            selected = []
            seen = set()
            for _, sentence, chunk in candidates:
                if sentence.casefold() in seen:
                    continue
                selected.append({
                    "quote": sentence,
                    "citation": _citation_label(chunk["paper_id"], chunk["page"]),
                    "evidence": chunk,
                })
                seen.add(sentence.casefold())
                if len(selected) >= max_quotes_per_field:
                    break
            row[field] = selected
        table.append(row)
    return table


def identify_research_gaps(chunks, min_papers_for_inference=2):
    """Separate explicit author statements from cautious recurring opportunities."""
    explicit = []
    future_directions = []
    theme_sources = {name: {} for name in OPPORTUNITY_THEMES}
    seen = set()
    seen_future = set()
    for chunk in chunks:
        for sentence in _sentences((chunk or {}).get("text")):
            if AUTHOR_FUTURE_DIRECTION.search(sentence):
                key = (chunk["paper_id"], sentence.casefold())
                if key not in seen_future:
                    future_directions.append({
                        "quote": sentence,
                        "evidence": chunk,
                        "citation": _citation_label(chunk["paper_id"], chunk["page"]),
                        "label": "Author-stated future direction phrase detected; verify surrounding context.",
                    })
                    seen_future.add(key)
            if EXPLICIT_GAP.search(sentence):
                key = (chunk["paper_id"], sentence.casefold())
                if key not in seen:
                    explicit.append({
                        "quote": sentence,
                        "evidence": chunk,
                        "citation": _citation_label(chunk["paper_id"], chunk["page"]),
                        "label": "Explicit gap phrase detected; verify the surrounding context.",
                    })
                    seen.add(key)
            for theme, pattern in OPPORTUNITY_THEMES.items():
                if pattern.search(sentence) and re.search(r"\b(?:challenge|limitation|difficult|uncertain|remain|lack|future|problem|issue|need)\w*\b", sentence, re.I):
                    theme_sources[theme].setdefault(chunk["paper_id"], chunk)
    inferred = []
    for theme, sources in theme_sources.items():
        if len(sources) >= min_papers_for_inference:
            inferred.append({
                "theme": theme,
                "label": "Potential opportunity inferred from recurring challenges; researcher review required",
                "sources": [sources[key] for key in sorted(sources)],
                "citation": " ".join(_citation_label(sources[k]["paper_id"], sources[k]["page"]) for k in sorted(sources)),
            })
    return {
        "explicit_gaps": explicit,
        "future_directions": future_directions,
        "inferred_opportunities": inferred,
    }


def verify_claim_support(claim, cited_paper_ids, evidence):
    """Conservative lexical support check; this is a screening heuristic, not NLI."""
    ids = {str(value).strip() for value in cited_paper_ids if str(value).strip()}
    matching = [item for item in evidence if item.get("paper_id") in ids]
    if not ids:
        return {"status": "unsupported", "score": 0.0, "reason": "No source citation supplied."}
    if not matching:
        return {"status": "unsupported", "score": 0.0, "reason": "Citation does not match a retrieved source."}
    normalize = lambda value: " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))
    target = normalize(claim)
    stop = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "into", "their", "they", "have", "has", "been", "using", "based", "paper", "study"}
    terms = {word for word in target.split() if len(word) > 2 and word not in stop}
    if not terms:
        return {"status": "uncertain", "score": 0.0, "reason": "Claim has too little analyzable content."}
    source_terms = set()
    exact = False
    for item in matching:
        body = normalize(item.get("text", ""))
        exact |= bool(target and target in body)
        source_terms.update(body.split())
    score = 1.0 if exact else len(terms & source_terms) / len(terms)
    status = "supported (exact text)" if exact else "partial; manual review" if score >= 0.5 else "unsupported by lexical check"
    return {"status": status, "score": round(score, 3), "reason": "Exact text match." if exact else "Token coverage heuristic; semantic entailment is not verified."}


def verify_answer_support(answer, evidence):
    """Verify exact cited text or resolve numbered citations; paraphrases stay uncertain."""
    if not answer or not evidence:
        return {"status": "unsupported", "reason": "No answer or retrieved evidence was supplied."}
    from .llm_generator import is_generated_answer_grounded, prepare_evidence

    if is_generated_answer_grounded(answer, evidence):
        return {
            "status": "exact source text and citation matched",
            "reason": "Every checked claim line matches selected source text and a source label.",
        }

    # Extractive Qwen fallbacks intentionally contain complete passages, which
    # can be longer than prepare_evidence's model prompt limit. Validate those
    # bullets against the original full passage and its exact source label.
    if str(answer).lstrip().startswith("Evidence fallback (Qwen"):
        source_text_by_label = {}
        for item in evidence:
            labels = prepare_evidence([item])
            if labels and isinstance(item, dict):
                source_label = labels[0].split("\n", 1)[0]
                source_text_by_label[source_label] = " ".join(
                    re.findall(r"[a-z0-9]+", clean_text(item.get("text", "")).casefold())
                )

        fallback_bullets = [
            line.strip() for line in str(answer).splitlines()
            if line.strip().startswith("- ")
        ]
        if fallback_bullets and source_text_by_label:
            exact_fallback = True
            for bullet in fallback_bullets:
                source_label = next(
                    (label for label in source_text_by_label if bullet.endswith(label)),
                    None,
                )
                if source_label is None:
                    exact_fallback = False
                    break
                passage = bullet[2:-len(source_label)].strip()
                normalized_passage = " ".join(
                    re.findall(r"[a-z0-9]+", passage.casefold())
                )
                if (
                    not normalized_passage
                    or normalized_passage not in source_text_by_label[source_label]
                ):
                    exact_fallback = False
                    break
            if exact_fallback:
                return {
                    "status": "exact source text and citation matched",
                    "reason": "Each extractive fallback passage matches the original retrieved text and its source label.",
                }

    allowed_labels = {
        item.split("\n", 1)[0]
        for item in prepare_evidence(evidence)
        if "\n" in item
    }
    source_map = {}
    for line in str(answer).splitlines():
        match = re.match(r"^\[(\d+)\]\s+(\[Source:.*\])$", line.strip())
        if match:
            source_map[match.group(1)] = match.group(2)
    references = set(re.findall(r"\[(\d+)\]", str(answer)))
    resolved = bool(references) and references.issubset(source_map) and all(
        source_map[number] in allowed_labels for number in references
    )
    if resolved:
        return {
            "status": "citations resolve; paraphrase semantics uncertain",
            "reason": "Numbered citations map to supplied evidence, but paraphrase entailment is not verified.",
        }
    return {
        "status": "unsupported or citation unresolved",
        "reason": "The answer could not be matched to supplied source text and valid citation labels.",
    }


def verify_paper_metadata(papers):
    """Check completeness and duplicates within selected metadata, without external validation claims."""
    doi_owners = {}
    checks = []
    for paper in papers:
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", clean_text(paper.get("doi", "")).casefold())
        conflicts = doi_owners.get(doi, []) if doi else []
        title = clean_text(paper.get("title", ""))
        if doi and title:
            doi_owners.setdefault(doi, []).append(title)
        checks.append({
            "paper_id": _source_id(paper),
            "title": title or "Missing",
            "authors": clean_text(paper.get("authors", "")) or "Missing",
            "year": str(paper.get("year") or "Missing"),
            "doi": doi or "Missing",
            "metadata_status": "incomplete" if not title or not paper.get("authors") or not paper.get("year") else "fields present; not independently verified",
            "content_status": paper.get("content_status", "not processed"),
            "pdf_title_status": paper.get("metadata_check", "not checked"),
            "doi_conflict": bool(conflicts and any(value.casefold() != title.casefold() for value in conflicts)),
        })
    return checks


def verify_metadata_against_crossref(papers, lookup=None):
    """Compare selected metadata with Crossref DOI records; no changes are persisted."""
    if lookup is None:
        from .academic_search import lookup_crossref_doi

        lookup = lookup_crossref_doi

    def normalize_doi(value):
        return re.sub(
            r"^https?://(dx\.)?doi\.org/",
            "",
            clean_text(value).casefold(),
        ).strip()

    def title_overlap(left, right):
        a = set(re.findall(r"[a-z0-9]+", clean_text(left).casefold()))
        b = set(re.findall(r"[a-z0-9]+", clean_text(right).casefold()))
        return len(a & b) / len(a) if a else 0.0

    results = []
    for paper in papers:
        doi = normalize_doi(paper.get("doi", ""))
        result = {
            "paper_id": _source_id(paper),
            "doi": doi or "Missing",
            "crossref_status": "not checked",
            "title_overlap": None,
            "year_match": None,
        }
        if not doi:
            result["crossref_status"] = "cannot verify: DOI missing"
            results.append(result)
            continue
        try:
            record = lookup(doi)
        except Exception as error:
            result["crossref_status"] = f"verification unavailable: {error}"
            results.append(result)
            continue
        title_score = title_overlap(paper.get("title", ""), record.get("title", ""))
        result["crossref_title"] = record.get("title", "")
        result["title_overlap"] = round(title_score, 3)
        result["crossref_doi"] = normalize_doi(record.get("doi", ""))
        supplied_year = str(paper.get("year") or "")
        crossref_year = str(record.get("year") or "")
        result["year_match"] = (
            supplied_year == crossref_year
            if supplied_year and crossref_year
            else None
        )
        if result["crossref_doi"] != doi:
            result["crossref_status"] = "DOI mismatch; manual review"
        elif title_score < 0.8:
            result["crossref_status"] = "title mismatch; manual review"
        elif result["year_match"] is False:
            result["crossref_status"] = "year mismatch; manual review"
        else:
            result["crossref_status"] = "DOI record and title match; inspect author/year fields"
        results.append(result)
    return results


def evaluate_workflow(papers, comparison, gaps, draft, claims, evidence):
    """Report observable workflow coverage, never model-quality scores without labels."""
    selected_ids = {_source_id(paper) for paper in papers}
    covered_ids = {item["paper_id"] for item in evidence}
    claim_results = [verify_claim_support(claim["text"], claim.get("cited_paper_ids", []), evidence) for claim in claims]
    valid = sum(result["status"].startswith("supported") for result in claim_results)
    known_ids = {_source_id(paper) for paper in papers}
    valid_citation_total = sum(
        bool(claim.get("cited_paper_ids"))
        and set(claim["cited_paper_ids"]).issubset(known_ids)
        for claim in claims
    )
    comparison_fields = list(FIELDS)
    complete_cells = sum(bool(row.get(field)) for row in comparison for field in comparison_fields)
    total_cells = len(comparison) * len(comparison_fields)
    sections = draft.get("sections", {})
    explicit_gaps = gaps.get("explicit_gaps", [])
    gap_support = sum(
        any(
            source.get("paper_id") == item.get("evidence", {}).get("paper_id")
            for source in evidence
        )
        for item in explicit_gaps
    )
    inferred_supported = sum(
        len({source.get("paper_id") for source in item.get("sources", [])}) >= 2
        for item in gaps.get("inferred_opportunities", [])
    )
    return {
        "selected_paper_coverage": len(covered_ids & selected_ids) / len(selected_ids) if selected_ids else 0.0,
        "comparison_field_coverage": complete_cells / total_cells if total_cells else 0.0,
        "claim_lexical_support": valid / len(claim_results) if claim_results else None,
        "citation_correctness": valid_citation_total / len(claims) if claims else None,
        "gap_support_coverage": gap_support / len(explicit_gaps) if explicit_gaps else None,
        "inferred_opportunity_source_coverage": inferred_supported / len(gaps.get("inferred_opportunities", [])) if gaps.get("inferred_opportunities") else None,
        "retrieval_relevance_at_k": None,
        "retrieval_relevance_note": "Requires manually judged query-to-paper relevance labels; not scored for this run.",
        "explicit_gap_count": len(explicit_gaps),
        "inferred_opportunity_count": len(gaps.get("inferred_opportunities", [])),
        "draft_section_completeness": sum(bool(points) for points in sections.values()) / len(sections) if sections else 0.0,
        "interpretation": "Coverage, citation-ID checks, and lexical screening only; none establish semantic entailment or scholarly correctness.",
    }
