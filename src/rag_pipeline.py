import os
import re
import time
from difflib import SequenceMatcher

import faiss
import pandas as pd

# Works both with `python src/rag_pipeline.py` and
# `python -m src.rag_pipeline` from the project root.
try:
    from .llm_generator import (
        generate_answer,
        question_type,
        research_gap_evidence_score,
        summarize_research_gap_evidence,
    )
except ImportError:
    from llm_generator import (
        generate_answer,
        question_type,
        research_gap_evidence_score,
        summarize_research_gap_evidence,
    )


# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_PATH = os.path.join(BASE_DIR, "dataset", "processed", "chunks.csv")
FAISS_PATH = os.path.join(BASE_DIR, "dataset", "processed", "faiss_index.index")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
INITIAL_TOP_K = 50
FINAL_TOP_K = 5


# ============================================================
# COLUMN / TEXT HELPERS
# ============================================================
def safe_text(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def normalize_text(text):
    return re.sub(r"\s+", " ", safe_text(text).lower()).strip()


def get_column(df, possible_names):
    for name in possible_names:
        if name in df.columns:
            return name
    return None


# ============================================================
# LOAD DATA AND MODELS
# ============================================================
def _load_models():
    """Load embedding and reranking models only when a query needs them."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    print(f"Loading reranker: {RERANKER_MODEL}")
    cross_encoder = CrossEncoder(RERANKER_MODEL)
    return embedder, cross_encoder


def load_resources(load_models=True):
    if not os.path.isfile(CHUNKS_PATH):
        raise FileNotFoundError(f"Chunks CSV not found: {CHUNKS_PATH}")
    if not os.path.isfile(FAISS_PATH):
        raise FileNotFoundError(f"FAISS index not found: {FAISS_PATH}")

    print("Loading processed academic chunks...")
    df = pd.read_csv(CHUNKS_PATH)
    if df.empty:
        raise ValueError("chunks.csv contains no rows.")

    text_col = get_column(df, ["text", "chunk", "content"])
    if text_col is None:
        raise ValueError(
            "Could not identify a text column in chunks.csv. "
            f"Available columns: {list(df.columns)}"
        )

    index_obj = faiss.read_index(FAISS_PATH)
    if index_obj.ntotal != len(df):
        raise ValueError(
            f"FAISS contains {index_obj.ntotal} vectors but chunks.csv has "
            f"{len(df)} rows. The vector index and CSV must have the same "
            "row order and size."
        )

    if load_models:
        embedder, cross_encoder = _load_models()
    else:
        embedder = cross_encoder = None

    cols = {
        "text": text_col,
        "paper_id": get_column(df, ["paper_id", "paperId", "id"]),
        "title": get_column(df, ["title", "paper_title"]),
        "page": get_column(df, ["page", "page_number", "page_no"]),
        "year": get_column(df, ["year", "publication_year"]),
    }
    metadata_path = os.path.join(BASE_DIR, "dataset", "processed", "papers_metadata.csv")
    if os.path.isfile(metadata_path):
        metadata_df = pd.read_csv(metadata_path)
        required_metadata = {"paper_number", "title"}
        if required_metadata.issubset(metadata_df.columns):
            associated_sources = {}
            paper_id_col = cols["paper_id"]
            title_col = cols["title"]
            for _, metadata_row in metadata_df.iterrows():
                paper_number = pd.to_numeric(
                    metadata_row.get("paper_number"), errors="coerce"
                )
                if pd.isna(paper_number):
                    continue

                expected_paper_id = f"P{int(paper_number):03d}"
                matching_chunks = df[
                    df[paper_id_col].astype(str).str.strip() == expected_paper_id
                ]
                if matching_chunks.empty:
                    continue

                metadata_title = safe_text(metadata_row.get("title", ""))
                chunk_title = safe_text(matching_chunks.iloc[0].get(title_col, ""))
                if (
                    not metadata_title
                    or normalize_text(metadata_title) != normalize_text(chunk_title)
                ):
                    continue

                file_name = safe_text(matching_chunks.iloc[0].get("file_name", ""))
                if (
                    not file_name
                    or file_name.lower() == "nan"
                    or os.path.basename(file_name) != file_name
                ):
                    continue

                pdf_path = os.path.join(BASE_DIR, "dataset", "papers", file_name)
                if not os.path.isfile(pdf_path):
                    continue

                source_info = metadata_row.to_dict()
                source_info["pdf_file"] = file_name
                associated_sources[file_name] = source_info

            cols["associated_sources"] = associated_sources
        else:
            cols["associated_sources"] = {}
    else:
        cols["associated_sources"] = {}
    print(f"Chunks loaded: {len(df)} | FAISS vectors: {index_obj.ntotal}")
    return df, index_obj, embedder, cross_encoder, cols


# Keep local corpus/index data available for existing helpers and tests, but
# do not download or initialize model weights merely by importing this module.
chunks_df, index, _, _, COLS = load_resources(load_models=False)
embedding_model = None
reranker = None
TEXT_COL = COLS["text"]
ASSOCIATED_SOURCES = COLS.get("associated_sources", {})
_RESOURCES_LOADED = False


def ensure_resources_loaded():
    """Load the embedding and reranking models on the first query."""
    global embedding_model, reranker, _RESOURCES_LOADED

    if _RESOURCES_LOADED:
        return
    embedding_model, reranker = _load_models()
    _RESOURCES_LOADED = True


def field(item, key, default="Unknown"):
    column = COLS.get(key)
    if column is None:
        return default
    value = safe_text(item.get(column, ""))
    return value if value else default


def get_paper_id(item):
    return field(item, "paper_id")


def get_title(item):
    return field(item, "title", "Untitled paper")


def get_page(item):
    return field(item, "page")


def get_year(item):
    return field(item, "year", "")


# ============================================================
# CHUNK FILTERING
# ============================================================

_TRAILING_REF_HEADING_RE = re.compile(
    r"(?:^|\s)(?:references|bibliography|works\s+cited|refer(?:\u02c6|\^)?(?:\u00ea|e)ncias)\s*:?\s+",
    re.IGNORECASE,
)
_ACK_TAIL_RE = re.compile(
    r"\s+acknowledg(?:e)?ments?(?:\s+and\s+disclosure\s+of\s+funding)?\b.*$",
    re.IGNORECASE | re.DOTALL,
)
_REF_TAIL_CUE_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}\b|\[\d{1,3}\]|\barxiv\b|\bdoi:|\bproceedings\b|\bpages?\s*\d|\bpp\.\s*\d)",
    re.IGNORECASE,
)


def strip_trailing_references(text):
    """Trim a bibliography section tail while keeping preceding prose intact."""
    text = safe_text(text)
    if not text:
        return ""
    for match in _TRAILING_REF_HEADING_RE.finditer(text):
        head = text[: match.start()].strip()
        tail = text[match.end() :].strip()
        if len(head.split()) >= 25 and len(_REF_TAIL_CUE_RE.findall(tail)) >= 2:
            cleaned_head = _ACK_TAIL_RE.sub("", head).strip()
            return cleaned_head if len(cleaned_head.split()) >= 20 else head
    return text


def is_reference_chunk(text):
    text = safe_text(text)

    if not text:
        return True

    lower = text.lower()
    stripped = text.strip()

    # Do not treat ordinary prose mentioning references as a bibliography.
    if re.match(r"^(?:references|bibliography|works cited)\s*:?\s*$", stripped, re.IGNORECASE):
        return True

    if re.match(
        r"^(?:references|bibliography|works cited)\s*:?\s*(?:\[?\d{1,3}\]?\s|$)",
        stripped,
        re.IGNORECASE,
    ):
        return True

    year_count = len(re.findall(r"\b(?:19|20)\d{2}\b", text))
    # Match both "[450] Rasley" and "[450] J. Rasley" / "[12] A. B. Smith"
    numbered_entries = len(
        re.findall(r"(?:^|\s)\[\d{1,3}\]\s+(?:[A-Z]\.\s*){0,3}[A-Z][A-Za-z-]+", text)
    )
    initialed_entries = len(
        re.findall(r"(?:^|\s)\[\d{1,3}\]\s+(?:[A-Z]\.\s*){1,3}[A-Z][A-Za-z-]+", text)
    )
    doi_count = len(re.findall(r"https?://doi\.org/|\bdoi:\s*10\.", lower))
    arxiv_count = len(re.findall(r"\barxiv(?:\.org|\s*:|\s+preprint)\b", lower))
    arxiv_id_count = len(re.findall(r"\barxiv\s*:\s*\d{4}\.\d{4,5}", lower))
    page_range_count = len(
        re.findall(r"\b(?:pp\.?|pages?)\s*\d+\s*[-\u2013]\s*\d+\b", lower)
    )
    author_year_entries = len(
        re.findall(
            r"(?:[A-Z]\.\s+[A-Z][A-Za-z-]+|[A-Z][A-Za-z-]+,\s+[A-Z]\.)[^.\n]{0,40}\.\s*(?:\(?\s*(?:19|20)\d{2}\s*\)?)\.",
            text,
        )
    )
    publication_signals = sum(
        signal in lower
        for signal in [
            "in proceedings of",
            "in proc.",
            "proceedings of the",
            "advances in neural information processing systems",
            "association for computational linguistics",
            "journal of ",
            "transactions on ",
            "international conference on ",
            "conference on empirical methods",
            "unpublished manuscript",
            "retrieved from http",
            "available at: http",
            "arxiv preprint",
            "preprint arxiv",
            "vol.",
            "pp.",
            "isbn",
        ]
    )

    # Identifier-only chunks and combinations of bibliography signals are
    # strong evidence; a single inline citation or publication mention is not.
    if len(stripped.split()) < 20 and re.search(r"\barxiv\s*:\s*\d", lower):
        return True
    if doi_count >= 2:
        return True
    if numbered_entries >= 3 and year_count >= 2:
        return True
    if initialed_entries >= 2 and (year_count >= 1 or publication_signals >= 1 or arxiv_id_count >= 1):
        return True
    if numbered_entries >= 2 and (publication_signals >= 1 or arxiv_id_count >= 1 or page_range_count >= 1):
        return True
    if numbered_entries >= 1 and year_count >= 2 and (publication_signals >= 1 or arxiv_id_count >= 1 or page_range_count >= 1):
        return True
    if arxiv_id_count >= 1 and (publication_signals >= 2 or page_range_count >= 1 or author_year_entries >= 1):
        return True
    if author_year_entries >= 2 and (publication_signals >= 1 or page_range_count >= 1 or doi_count >= 1 or arxiv_count >= 1):
        return True
    if year_count >= 4 and publication_signals >= 2:
        return True
    if arxiv_count >= 3 and year_count >= 2:
        return True

    return False

# ============================================================
# QUERY INTENT SCORING
# ============================================================
INTENT_TERMS = {
    "LIMITATION": [
        "limitation", "limitations", "limited scope", "challenge", "challenges",
        "drawback", "drawbacks", "disadvantage", "shortcoming", "constraint",
        "constrained", "insufficient", "inefficient", "failure", "fails to",
        "cannot", "unable", "fragile", "inadequate", "inaccurate",
        "hallucination", "latency", "retrieval adequacy", "reasoning depth",
        "restricted", "difficult", "overhead", "degradation", "poor performance",
        "noise", "contradictory information", "production-ready",
        "production ready", "production readiness", "retrieval efficiency",
        "document recall", "data security",
    ],
    "RESEARCH_GAP": [
        "research gap", "research gaps", "future work", "future research",
        "open question", "underexplored", "unexplored", "remain unclear",
        "further research", "needs investigation", "not been studied",
        "open research question", "unresolved research question",
        "research opportunity", "scaling law", "fine-tuning",
        "little research", "lack of research", "future direction",
        "future directions", "future trend", "future trends",
        "prospective avenue", "prospective avenues",
    ],
    "EVALUATION": [
        "evaluation", "evaluate", "evaluating", "metric", "metrics",
        "benchmark", "assessment", "faithfulness", "context relevance",
        "answer relevance", "hit rate", "mrr", "ndcg",
    ],
    "LONG_CONTEXT": [
        "long context", "long-context", "super-long context",
        "context length", "long context llm",
    ],
    "DATASET": ["dataset", "data set", "benchmark", "corpus", "training data", "test set"],
    "TECHNIQUE": ["method", "methodology", "technique", "algorithm", "approach", "framework"],
    "METRIC": ["evaluation", "accuracy", "precision", "recall", "f1", "metric", "performance"],
    "COMPARISON": ["compare", "compared", "comparison", "difference", "whereas", "versus", "while"],
    "HOW": ["process", "step", "retrieve", "retrieval", "embedding", "rerank", "generate", "pipeline"],
    "DEFINITION": ["definition", "refers to", "is an approach", "is a method", "is a technique", "combines"],
}

LIMITATION_DETAIL_PATTERN = re.compile(
    r"\b(?:insufficient|inefficien\w*|cannot|unable|fail(?:s|ed|ure)?|"
    r"limited scope|limited (?:context|coverage|capacity|ability)|"
    r"inadequate|inaccurate|hallucinat\w*|latency|overhead|degrad\w*|"
    r"nois\w*|contradictory information|substantial noise|costly|expensive|"
    r"high cost|computational cost|constrain\w*|difficult\w*|challenge\w*|"
    r"lack of|poor performance|irrelevant|error\w*|detrimentally affect|"
    r"retrieval efficiency|document recall|data security|"
    r"multi-step reasoning|"
    r"single (?:\(?once\)? )?retrieval step)\b",
    re.IGNORECASE,
)
EVALUATION_EVIDENCE_PATTERN = re.compile(
    r"\b(?:evaluation|evaluat\w*|metric\w*|benchmark\w*|"
    r"assessment|assess\w*|faithfulness|context relevance|"
    r"answer relevance|hit rate|mrr|ndcg|f1(?:-score)?|"
    r"exact match|bleu|rouge|precision|recall|accuracy|"
    r"manual or automatic|qualitative evaluation)\b",
    re.IGNORECASE,
)
LONG_CONTEXT_EVIDENCE_PATTERN = re.compile(
    r"\b(?:long[- ]contexts?|super[- ]long contexts?|"
    r"context length|long-context llm)\b",
    re.IGNORECASE,
)
LONG_CONTEXT_RAG_RELATION_PATTERN = re.compile(
    r"\b(?:rag|retrieval|retriever|retrieving|generation|"
    r"language models?)\b",
    re.IGNORECASE,
)


def evaluation_evidence_score(text):
    lower = normalize_text(text)
    if not EVALUATION_EVIDENCE_PATTERN.search(lower):
        return 0

    score = 5
    if re.search(
        r"\b(?:hit rate|mrr|ndcg|f1(?:-score)?|exact match|"
        r"bleu|rouge|precision|recall|accuracy)\b",
        lower,
    ):
        score += 6
    if re.search(
        r"\b(?:context relevance|answer faithfulness|answer relevance|"
        r"noise robustness|negative rejection|information integration|"
        r"counterfactual robustness)\b",
        lower,
    ):
        score += 3
    if re.search(r"\bmanual or automatic\b", lower):
        score += 8
    elif re.search(
        r"\b(?:qualitative evaluation|automatic evaluation|manual evaluation)\b",
        lower,
    ):
        score += 2
    if re.search(
        r"\b(?:table|figure|chapter|section)\s+(?:i{1,3}|iv|v|"
        r"\d+)\b",
        lower,
    ) and len(lower.split()) < 45:
        return 0
    return score


def long_context_evidence_score(text):
    lower = normalize_text(text)
    if not (
        LONG_CONTEXT_EVIDENCE_PATTERN.search(lower)
        and LONG_CONTEXT_RAG_RELATION_PATTERN.search(lower)
    ):
        return 0

    score = 6
    if re.search(
        r"\b(?:rag vs long context|retrieval and reasoning process|"
        r"generation solely relying on long context|"
        r"developing new rag methods)\b",
        lower,
    ):
        score += 4
    return score


def query_terms(question, qtype):
    q = normalize_text(question)
    stop_words = {
        "what", "which", "when", "where", "why", "how", "does", "are", "is",
        "the", "a", "an", "of", "for", "in", "on", "to", "and", "with",
        "between", "explain", "describe", "discuss", "please", "there", "any",
        "main", "key", "define", "definition", "meaning",
    }
    terms = {
        token for token in re.findall(r"[a-z][a-z0-9]*", q)
        if len(token) > 2 and token not in stop_words
    }
    terms.update(INTENT_TERMS.get(qtype, []))
    return terms


def is_rag_definition_question(question):
    return bool(
        re.search(
            r"\b(?:retrieval[\s-]+augmented[\s-]+generation|rag)\b",
            normalize_text(question),
        )
    )


def rag_definition_score(sentence):
    lower = normalize_text(sentence)
    lower = re.sub(r"(?<=\w)-\s+(?=\w)", "", lower)
    mentions_rag = re.search(
        r"\b(?:retrieval[\s-]+augmented[\s-]+generation|rag)\b",
        lower,
    )
    explanation = re.sub(
        r"\b(?:retrieval[\s-]+augmented[\s-]+generation|rag)\b",
        " ",
        lower,
    )
    has_retrieved_material = re.search(
        r"\b(?:documents?|passages?|chunks?|information|knowledge|context|sources?|databases?)\b",
        explanation,
    )
    has_retrieval = re.search(
        r"\bretriev\w*(?:\s+\w+){0,4}\s+"
        r"(?:documents?|passages?|chunks?|information|knowledge|context|sources?)\b|"
        r"\binformation retrieval\b",
        explanation,
    )
    has_external_knowledge = re.search(
        r"\b(?:external|outside)\s+(?:knowledge|databases?|sources?)\b|"
        r"\bknowledge\s+from\s+(?:external\s+)?databases?\b",
        explanation,
    )
    has_generation = re.search(r"\bgenerat\w*\b", explanation)
    has_model = re.search(
        r"\b(?:language models?|generative models?|llms?)\b",
        explanation,
    )
    has_output = re.search(r"\b(?:answers?|responses?)\b", explanation)
    has_generation_target = has_model or has_output
    explains_relationship = re.search(
        r"\b(?:combin\w*|integrat\w*|augment(?:s|ing)|incorporat\w*|"
        r"ground\w*|provid\w*|suppl\w*|feed\w*|use|uses|used|using|enabl\w*|"
        r"retrieves?|retrieved|retrieving|generates?|generated|generating)\b",
        explanation,
    )
    has_full_term = bool(mentions_rag and mentions_rag.group(0) != "rag")
    explains_external_knowledge = bool(
        has_full_term
        and has_external_knowledge
        and has_retrieved_material
        and explains_relationship
    )

    if not (
        mentions_rag
        and has_retrieved_material
        and explains_relationship
        and (
            (
                has_retrieval
                and has_generation_target
                and (has_generation or (has_model and has_output))
            )
            or explains_external_knowledge
        )
    ):
        return 0

    return 5


def question_subject_terms(question, qtype):
    terms = {
        term for term in query_terms(question, qtype)
        if " " not in term
    }
    intent_tokens = {
        token
        for phrase in INTENT_TERMS.get(qtype, [])
        for token in re.findall(r"[a-z][a-z0-9-]+", phrase)
    }
    return terms - intent_tokens


def question_matches_subject(text, question, qtype):
    lower = normalize_text(text)
    if (
        qtype == "DEFINITION"
        and is_rag_definition_question(question)
        and re.search(r"\brag\b", lower)
    ):
        return True
    question_lower = normalize_text(question)
    if qtype == "LIMITATION" and re.search(
        r"\bproduction[- ](?:ready|readiness)\b", question_lower
    ):
        return bool(re.search(
            r"\b(?:production[- ]ready|engineering requirements|"
            r"retrieval efficiency|document recall|data security|"
            r"inadvertent disclosure)\b",
            lower,
        ))
    if qtype == "LIMITATION" and re.search(
        r"\b(?:noise|noisy|contradictory|adversarial|counterfactual)\b",
        question_lower,
    ):
        return bool(re.search(
            r"\b(?:noise|noisy|contradictory|adversarial|counterfactual|"
            r"detrimentally affect|misinformation)\b",
            lower,
        ))
    if qtype == "LIMITATION" and is_rag_definition_question(question):
        return bool(re.search(
            r"\b(?:rag|retrieval|retriever|retrieved|augmentation|augmented)\b",
            lower,
        ))
    if qtype == "RESEARCH_GAP":
        topic_patterns = (
            (
                r"\b(?:scaling laws?|inverse scaling)\b",
                r"\b(?:scaling laws?|inverse scaling)\b",
            ),
            (r"\bfine[- ]tuning\b", r"\bfine[- ]tuning\b"),
            (
                r"\bproduction[- ](?:ready|readiness)\b",
                r"\b(?:production[- ]ready|retrieval efficiency|"
                r"document recall|data security|inadvertent disclosure)\b",
            ),
            (
                r"\blong[- ]context|super[- ]long context\b",
                r"\blong[- ]context|super[- ]long context\b",
            ),
            (
                r"\b(?:noise|noisy|contradictory|adversarial|counterfactual)\b",
                r"\b(?:noise|noisy|contradictory|adversarial|counterfactual|"
                r"misinformation|robustness)\b",
            ),
        )
        for question_pattern, evidence_pattern in topic_patterns:
            if re.search(question_pattern, question_lower):
                return bool(re.search(evidence_pattern, lower))
        if is_rag_definition_question(question) and re.search(r"\brag\b", lower):
            return True
    if qtype == "EVALUATION":
        return evaluation_evidence_score(lower) > 0
    if qtype == "LONG_CONTEXT":
        return long_context_evidence_score(lower) > 0
    subject_terms = question_subject_terms(question, qtype)
    if not subject_terms:
        return True
    return any(
        re.search(
            rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])",
            lower,
        )
        for term in subject_terms
    )


def intent_score(text, qtype, question=""):
    lower = normalize_text(text)
    terms = INTENT_TERMS.get(qtype, [])
    score = sum(3 for term in terms if term in lower)

    if qtype == "LIMITATION":
        # Stronger boost for directly expressed limitation statements.
        if any(phrase in lower for phrase in [
            "limitations persist", "inherent limitations", "cannot be guaranteed",
            "remains constrained", "is insufficient", "limited scope",
            "major challenge", "key challenge", "main limitation",
        ]):
            score += 4
        secondary_signals = [
            "high cost",
            "computational cost",
            "substantial noise",
            "retrieval error",
            "poor performance",
            "retrieval efficiency",
            "document recall",
            "data security",
            "contradictory information",
        ]
        if any(term in lower for term in secondary_signals) and question_matches_subject(text, question, qtype):
            score += 1
        if re.search(
            r"\bproduction[- ](?:ready|readiness)\b",
            normalize_text(question),
        ) and re.search(
            r"\b(?:retrieval efficiency|document recall|data security|"
            r"inadvertent disclosure)\b",
            lower,
        ):
            score += 6
    return score


def lexical_relevance(text, terms):
    lower = normalize_text(text)
    return sum(
        1 for term in terms
        if re.search(
            rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])",
            lower,
        )
    )



_SENT_ABBREV_RE = re.compile(
    r"\b(?:et al|e\.g|i\.e|cf|vs|fig|figs|eq|sec|no|vol|pp|dr|prof|mr|ms|jr|sr|approx|resp)\.",
    re.IGNORECASE,
)


def _split_preserving_abbrevs(text):
    marker = "\ue000"
    protected = _SENT_ABBREV_RE.sub(lambda m: m.group(0)[:-1] + marker, text)
    return [p.replace(marker, ".") for p in re.split(r"(?<=[.!?])\s+", protected)]


def definition_score(text, question):
    lower = normalize_text(text)
    if not question_matches_subject(text, question, "DEFINITION"):
        return 0

    if is_rag_definition_question(question):
        return max(
            (
                rag_definition_score(sentence)
                for sentence in _split_preserving_abbrevs(safe_text(text))
            ),
            default=0,
        )

    definition_cues = [
        r"\b(?:refers to|defined as|can be defined as|consists of|comprises)\b",
        r"\b(?:is|are)\s+(?:a|an|the)\s+(?:\w+\s+){0,3}(?:method|approach|technique|framework|system|process|model|strategy|architecture|paradigm)\b",
        r"\b(?:combines|integrates|incorporates|augments|retrieves|enables)\b",
    ]
    score = sum(2 for cue in definition_cues if re.search(cue, lower))
    if score:
        score += min(2, lexical_relevance(text, question_subject_terms(question, "DEFINITION")))
    return score


# ============================================================
# STEP 1: FAISS RETRIEVAL
# ============================================================

def is_unhelpful_chunk(text):
    text = safe_text(text)

    if not text:
        return True

    if is_reference_chunk(text):
        return True

    lower = text.lower()

    metadata_terms = [
        "index terms",
        "keywords:",
        "key words:",
        "corresponding author",
        "all rights reserved",
    ]

    if any(lower.startswith(term) for term in metadata_terms):
        return True

    if len(lower.split()) < 80 and any(term in lower for term in metadata_terms):
        return True

    return False



def retrieve_candidates(question, top_k=INITIAL_TOP_K):
    ensure_resources_loaded()
    print(f"Retrieving up to {top_k} candidates...")
    query_embedding = embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    search_k = min(top_k, index.ntotal)
    distances, indices = index.search(query_embedding, search_k)
    candidates = []
    seen_indices = set()

    def add_candidate(idx, rank, faiss_score):
        if idx < 0 or idx >= len(chunks_df):
            return
        row = chunks_df.iloc[int(idx)]
        source = ASSOCIATED_SOURCES.get(safe_text(row.get("file_name", "")))
        if source is None:
            return

        expected_paper_id = f"P{int(source['paper_number']):03d}"
        if safe_text(row.get("paper_id", "")) != expected_paper_id:
            return
        if normalize_text(row.get("title", "")) != normalize_text(source.get("title", "")):
            return

        norm_doi = lambda d: re.sub(r"^https?://(?:dx\.)?doi\.org/", "", safe_text(d).casefold()).rstrip("/")
        row_doi = norm_doi(row.get("doi", ""))
        source_doi = norm_doi(source.get("doi", ""))
        if row_doi and source_doi and row_doi != source_doi:
            return
        text = safe_text(row.get(TEXT_COL, ""))
        if is_unhelpful_chunk(text):
            return
        item = row.to_dict()
        item["_faiss_rank"] = rank + 1
        item["_faiss_score"] = float(faiss_score)
        candidates.append(item)

    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(chunks_df):
            continue
        seen_indices.add(int(idx))
        add_candidate(idx, rank, distances[0][rank])

    qtype = question_type(question)
    question_lower = normalize_text(question)
    topic_specific_limitation = qtype == "LIMITATION" and bool(re.search(
        r"\b(?:production[- ]ready|production readiness|noise|noisy|"
        r"contradictory|adversarial|counterfactual)\b",
        question_lower,
    ))
    if qtype in {"RESEARCH_GAP", "EVALUATION", "LONG_CONTEXT"} or topic_specific_limitation:
        extras = []
        for idx, row in chunks_df.iterrows():
            if idx in seen_indices:
                continue
            item = row.to_dict()
            ev_score = candidate_evidence_score(item, question)
            if ev_score > 0:
                extras.append((ev_score, idx))
        extras.sort(key=lambda pair: pair[0], reverse=True)
        for _, idx in extras[:25]:
            add_candidate(idx, search_k + idx, 0.0)

    print(f"Retrieved {len(candidates)} usable candidates.")
    return candidates


# ============================================================
# STEP 2: CROSS-ENCODER RERANKING
# ============================================================
def rerank_candidates(question, candidates):
    if not candidates:
        return []
    ensure_resources_loaded()

    qtype = question_type(question)
    terms = query_terms(question, qtype)
    valid, pairs = [], []
    for item in candidates:
        text = safe_text(item.get(TEXT_COL, ""))
        if is_unhelpful_chunk(text):
            continue
        valid.append(item)
        pairs.append([question, text])

    if not pairs:
        return []

    cross_scores = reranker.predict(pairs)
    ranked = []
    for item, cross_score in zip(valid, cross_scores):
        text = safe_text(item.get(TEXT_COL, ""))
        lex_score = lexical_relevance(text, terms)
        intent = intent_score(text, qtype, question)
        definition = definition_score(text, question) if qtype == "DEFINITION" else 0
        # Query intent is explicitly weighted so a limitation question
        # is not dominated by definition-related text.
        final_score = (
            float(cross_score)
            + 0.12 * lex_score
            + 0.8 * intent
            + 1.5 * definition
        )
        result = dict(item)
        result["_cross_score"] = float(cross_score)
        result["_lexical_score"] = lex_score
        result["_intent_score"] = intent
        result["_definition_score"] = definition
        result["_final_score"] = final_score
        ranked.append(result)

    ranked.sort(key=lambda item: item["_final_score"], reverse=True)
    return ranked


# ============================================================
# STEP 3: SELECT RELEVANT EVIDENCE
# ============================================================
def select_evidence(candidates, question, final_k=FINAL_TOP_K):
    qtype = question_type(question)
    terms = query_terms(question, qtype)
    specific_terms = question_subject_terms(question, qtype)
    rare_subject_terms = {
        term for term in specific_terms
        if len(term) >= 4
        and sum(
            bool(re.search(
                rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])",
                normalize_text(text),
            ))
            for text in chunks_df[TEXT_COL]
        ) <= max(5, int(len(chunks_df) * 0.05))
    }
    selected, seen_text, seen_chunk_ids, paper_counts = [], set(), set(), {}

    if qtype == "DEFINITION":
        intent_candidates = [
            item for item in candidates
            if definition_score(item.get(TEXT_COL, ""), question) >= 3
        ]
    elif qtype == "COMPARISON":
        comparison_pairs = [
            ("sparse", "dense"),
        ]
        question_lower = normalize_text(question)
        required_pair = next(
            (
                pair for pair in comparison_pairs
                if all(term in question_lower for term in pair)
            ),
            None,
        )

        if required_pair:
            intent_candidates = [
                candidate for candidate in candidates
                if all(
                    re.search(
                        rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])",
                        normalize_text(safe_text(candidate.get(TEXT_COL, ""))),
                    )
                    for term in required_pair
                )
            ]
        else:
            intent_candidates = candidates

    elif qtype in {
        "LIMITATION", "RESEARCH_GAP", "EVALUATION", "LONG_CONTEXT"
    }:
        scored_candidates = [
            (candidate, candidate_evidence_score(candidate, question))
            for candidate in candidates
        ]
        intent_candidates = [
            candidate
            for candidate, score in scored_candidates
            if score > 0
        ]
        intent_candidates.sort(
            key=lambda item: (
                candidate_evidence_score(item, question),
                item.get("_final_score", 0),
            ),
            reverse=True,
        )
    else:
        intent_candidates = candidates

    for candidate in intent_candidates:
        if (
            qtype == "GENERAL"
            and candidate.get("_final_score", 0) < 0
        ):
            continue

        text = safe_text(candidate.get(TEXT_COL, ""))
        if is_unhelpful_chunk(text):
            continue
        normalized = normalize_text(text)
        chunk_id = safe_text(candidate.get("chunk_id", ""))
        if normalized in seen_text:
            continue
        if chunk_id and chunk_id in seen_chunk_ids:
            continue
        paper_id = get_paper_id(candidate)
        if qtype not in {
            "DEFINITION", "LIMITATION", "RESEARCH_GAP", "EVALUATION",
            "LONG_CONTEXT",
        }:
            if rare_subject_terms and not lexical_relevance(text, rare_subject_terms):
                continue
            subject_terms = specific_terms
            required_terms = 1 if len(subject_terms) <= 2 else 2
            if (
                subject_terms
                and lexical_relevance(text, subject_terms) < required_terms
            ):
                continue

        if (
            qtype == "GENERAL"
            and lexical_relevance(text, terms) < max(2, int(len(terms) * 0.75))
        ):
            continue
        if (
            terms
            and lexical_relevance(text, terms) == 0
            and qtype not in {
                "DEFINITION", "LIMITATION", "RESEARCH_GAP",
                "EVALUATION", "LONG_CONTEXT",
            }
        ):
            continue

        if paper_counts.get(paper_id, 0) >= 3:
            continue
        selected.append(dict(candidate))
        seen_text.add(normalized)
        if chunk_id:
            seen_chunk_ids.add(chunk_id)
        paper_counts[paper_id] = paper_counts.get(paper_id, 0) + 1
        if len(selected) >= final_k:
            break

    print(f"Selected {len(selected)} evidence chunks.")
    return selected


# ============================================================
# STEP 4: CLEAN AND RANK EVIDENCE SENTENCES
# ============================================================
def clean_sentence(sentence):
    sentence = re.sub(r"\s+", " ", safe_text(sentence))
    sentence = re.sub(r"\d*https?://\S+", "", sentence)
    sentence = re.sub(r'\beval/core concepts rag triad/?', '', sentence, flags=re.IGNORECASE)
    sentence = sentence.replace("ï¿½", "—").replace("�", "")
    sentence = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", sentence)
    sentence = re.sub(r"(\w)-\s+(\w)", r"\1\2", sentence)
    sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
    sentence = re.sub(r",\s*,+", ",", sentence)
    sentence = re.sub(r",\s*\.", ".", sentence)
    sentence = re.sub(r"[ ,;:]+(?=\.)", "", sentence)
    sentence = sentence.rstrip(" ,;:")
    sentence = re.sub(
        r"^\d+\s+.*?\babstract\s*[—–-]\s*",
        "",
        sentence,
        flags=re.IGNORECASE,
    )
    return sentence.strip()


def sentence_intent_score(sentence, qtype, question):
    lower = normalize_text(sentence)
    if qtype == "DEFINITION":
        return definition_score(sentence, question)

    if qtype == "LIMITATION" and not LIMITATION_DETAIL_PATTERN.search(lower):
        return 0

    if qtype == "LIMITATION" and re.search(
        r"\b(?:to|aims? to|designed to|intended to)\s+"
        r"(?:overcome|address|mitigate|alleviate|solve|tackle)\b",
        lower,
    ):
        return 0

    if qtype == "LIMITATION" and not re.search(
        r"\b(?:insufficient|inefficient|inefficienc\w*|cannot|unable|"
        r"fail(?:s|ed|ure)?|limited scope|inadequate|inaccurate|"
        r"hallucinat\w*|latency|overhead|degrad\w*|nois\w*|costly|"
        r"expensive|constrain\w*|shortcoming\w*|difficult\w*|"
        r"lack of|poor performance|retrieval efficiency|document recall|"
        r"data security|inadvertent disclosure|multi-step reasoning|"
        r"single (?:\(?once\)? )?retrieval step)\b",
        lower,
    ):
        return 0

    score = intent_score(lower, qtype, question)

    if qtype == "LIMITATION":
        score += 3

    elif qtype == "RESEARCH_GAP":
        if not summarize_research_gap_evidence(sentence):
            return 0
        return research_gap_evidence_score(sentence)

    elif qtype == "EVALUATION":
        return evaluation_evidence_score(sentence)

    elif qtype == "LONG_CONTEXT":
        return long_context_evidence_score(sentence)

    else:
        score += lexical_relevance(lower, query_terms("", qtype))

    return score


def is_unhelpful_sentence(sentence):
    lower = normalize_text(sentence)
    if len(lower) < 35 or "\ufffd" in lower:
        return True
    if re.match(r"^\d+\s+(?:table|figure)\b", lower):
        return True
    if lower.startswith((
        "this paper is organized",
        "the following section",
        "figure ",
        "fig.",
        "table ",
        "index terms",
        "keywords:",
    )):
        return True
    if re.search(r"(?:[—–,:;]|\.\.\.)\s*\.?$", lower):
        return True
    if re.match(
        r"^(?:at the end,?\s+)?(?:this|the)\s+(?:paper|article|study)\s+"
        r"(?:is organized|delineates|discusses|presents|reviews|examines)\b",
        lower,
    ):
        return True
    return False


def candidate_evidence_score(candidate, question):
    qtype = question_type(question)
    text = safe_text(candidate.get(TEXT_COL, ""))
    scores = []
    for raw_sentence in _split_preserving_abbrevs(text):
        sentence = clean_sentence(raw_sentence)
        if is_unhelpful_sentence(sentence):
            continue
        if not question_matches_subject(sentence, question, qtype):
            continue
        scores.append(sentence_intent_score(sentence, qtype, question))
    return max(scores, default=0)



def extract_clean_evidence(selected, question):
    qtype = question_type(question)
    evidence = []
    seen_by_paper = {}

    for candidate in selected:
        text = strip_trailing_references(safe_text(candidate.get(TEXT_COL, "")))

        if is_unhelpful_chunk(text):
            continue

        sentences = _split_preserving_abbrevs(text)

        for sentence_index, raw in enumerate(sentences):
            sentence = clean_sentence(raw)

            if is_unhelpful_sentence(sentence):
                continue

            normalized = normalize_text(sentence)

            if not normalized:
                continue

            if qtype == "COMPARISON":
                question_lower = normalize_text(question)
                if all(term in question_lower for term in ("sparse", "dense")):
                    sentence_lower = normalize_text(sentence)
                    if not all(
                        re.search(
                            rf"(?<![a-z0-9]){term}(?![a-z0-9])",
                            sentence_lower,
                        )
                        for term in ("sparse", "dense")
                    ):
                        continue

            score = sentence_intent_score(sentence, qtype, question)
            if (
                qtype == "LONG_CONTEXT"
                and score > 0
                and sentence_index > 0
            ):
                preceding = clean_sentence(sentences[sentence_index - 1])
                if not is_unhelpful_sentence(preceding):
                    sentence = f"{preceding} {sentence}"
                    normalized = normalize_text(sentence)

            if qtype == "DEFINITION" and (
                score < 3 or not question_matches_subject(sentence, question, qtype)
            ):
                continue

            if qtype in {
                "LIMITATION", "RESEARCH_GAP", "EVALUATION", "LONG_CONTEXT"
            } and score <= 0:
                continue
            if qtype == "RESEARCH_GAP" and score < 5:
                continue
            if qtype in {
                "LIMITATION", "RESEARCH_GAP", "EVALUATION", "LONG_CONTEXT"
            } and not question_matches_subject(sentence, question, qtype):
                continue

            paper_id = get_paper_id(candidate)
            prior_texts = seen_by_paper.setdefault(paper_id, [])
            if any(
                normalized == prior
                or (
                min(len(normalized), len(prior)) >= 80
                and SequenceMatcher(None, normalized, prior).ratio() >= 0.90
                )
                for prior in prior_texts
            ):
                continue

            evidence.append({
                "paper_id": paper_id,
                "title": get_title(candidate),
                "page": get_page(candidate),
                "year": get_year(candidate),
                "chunk_id": safe_text(candidate.get("chunk_id", "")),
                "authors": safe_text(candidate.get("authors", "")),
                "doi": safe_text(candidate.get("doi", "")),
                "paper_url": safe_text(candidate.get("paper_url", "")),
                "text": sentence,
                "score": score,
            })

            prior_texts.append(normalized)

    if qtype == "LONG_CONTEXT":
        evidence = [
            item
            for item in evidence
            if not any(
                item["paper_id"] == other["paper_id"]
                and item["page"] == other["page"]
                and len(normalize_text(item["text"])) >= 35
                and normalize_text(item["text"]) in normalize_text(other["text"])
                and len(normalize_text(item["text"]))
                < len(normalize_text(other["text"]))
                for other in evidence
            )
        ]

    evidence.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Limit duplicate evidence from the same paper.
    final_evidence = []
    paper_counts = {}

    limit = (
        3 if qtype == "DEFINITION"
        else 12 if qtype == "RESEARCH_GAP"
        else 6 if qtype in {"EVALUATION", "LONG_CONTEXT"}
        else 8
    )
    paper_limit = (
        12 if qtype in {"RESEARCH_GAP", "EVALUATION"}
        else 6 if qtype == "LONG_CONTEXT"
        else 3
    )

    for item in evidence:
        paper_id = item["paper_id"]

        if paper_counts.get(paper_id, 0) >= paper_limit:
            continue

        final_evidence.append(item)
        paper_counts[paper_id] = paper_counts.get(paper_id, 0) + 1

        if len(final_evidence) >= limit:
            break

    return final_evidence


# ============================================================
# STEP 5: COMPLETE RAG PIPELINE
# ============================================================

# ============================================================
# DISPLAY SELECTED OR CLEAN EVIDENCE
# ============================================================

def display_evidence(evidence, heading="EVIDENCE"):
    print(f"\n{heading}")
    print("-" * 70)

    if not evidence:
        print("No suitable evidence found.")
        return

    for number, item in enumerate(evidence, start=1):
        page = safe_text(item.get("page", "")) or get_page(item)
        print(f"\nEvidence {number}")
        print(f"Paper: {item.get('title', 'Untitled paper')}")
        print(f"Paper ID: {item.get('paper_id', 'Unknown')}")
        print(f"Page: {page}")
        print(f"Text: {item.get('text', '')}")

def answer_question(question):
    question = safe_text(question)
    if not question:
        return {
            "question": "",
            "answer": "Please enter a research question.",
            "evidence": [],
            "timings": {},
        }

    timings = {}
    qtype = question_type(question)
    print("\n" + "=" * 70)
    print("RAG ACADEMIC RESEARCH ASSISTANT")
    print("=" * 70)
    print(f"Question: {question}")
    print(f"Question type: {qtype}")

    print("\n[1/5] Retrieving academic chunks...")
    stage_start = time.perf_counter()
    candidates = retrieve_candidates(question, INITIAL_TOP_K)
    timings["retrieval_seconds"] = time.perf_counter() - stage_start
    print(f"Candidates retrieved: {len(candidates)}")

    print("\n[2/5] Reranking candidates...")
    stage_start = time.perf_counter()
    ranked = rerank_candidates(question, candidates)
    timings["reranking_seconds"] = time.perf_counter() - stage_start
    print(f"Candidates after reranking: {len(ranked)}")

    if ranked:
        print("\nTOP RERANKED CANDIDATES:")
        for rank, item in enumerate(ranked[:5], start=1):
            print(
                f"#{rank} {get_paper_id(item)} | Page {get_page(item)} | "
                f"Score {item['_final_score']:.4f} | "
                f"Intent {item['_intent_score']}"
            )
            print(safe_text(item.get(TEXT_COL, ""))[:450])

    print("\n[3/5] Selecting evidence...")
    stage_start = time.perf_counter()
    selected = select_evidence(ranked, question, FINAL_TOP_K)
    display_evidence(selected, "SELECTED CHUNKS")

    print("\n[4/5] Cleaning evidence...")
    clean_evidence = extract_clean_evidence(selected, question)
    timings["selection_and_cleaning_seconds"] = time.perf_counter() - stage_start
    display_evidence(clean_evidence, "CLEAN EVIDENCE")

    print("\n[5/5] Generating evidence-grounded answer...")
    if not clean_evidence:
        answer = (
            "The retrieved academic evidence is insufficient to answer "
            "this question reliably."
        )
    else:
        stage_start = time.perf_counter()
        answer = generate_answer(question, clean_evidence)
        timings["answer_generation_seconds"] = time.perf_counter() - stage_start

    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)
    print(answer)
    print("=" * 70)

    if answer.startswith("Evidence fallback (Qwen"):
        answer_origin = "Cited-evidence fallback; Qwen was unavailable or its output failed the source check"
    elif not clean_evidence:
        answer_origin = "Insufficient retrieved evidence"
    elif qtype in {
        "DEFINITION", "LIMITATION", "RESEARCH_GAP", "EVALUATION",
        "LONG_CONTEXT",
    }:
        answer_origin = "Evidence-only extraction by design for this question category; Qwen not used"
    else:
        answer_origin = (
            "Qwen-generated output accepted only when each claim exactly "
            "matches cited evidence text"
        )

    return {
        "question": question,
        "answer": answer,
        "evidence": clean_evidence,
        "answer_origin": answer_origin,
        "timings": timings,
    }


# ============================================================
# COMMAND-LINE ENTRY POINT
# ============================================================

# ============================================================
# INTERACTIVE MAIN LOOP
# Load models once and accept multiple questions.
# ============================================================

def main():
    print("\nRAG ACADEMIC RESEARCH ASSISTANT")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_question = input(
                "\nEnter your research question: "
            ).strip()

            if user_question.lower() in {"exit", "quit"}:
                print("Closing RAG Academic Research Assistant.")
                break

            if not user_question:
                print("Please enter a question.")
                continue

            answer_question(user_question)

        except KeyboardInterrupt:
            print("\nApplication stopped.")
            break

        except Exception as error:
            print(f"\nError processing this question: {error}")
            print("You can try another question.")


if __name__ == "__main__":
    main()
