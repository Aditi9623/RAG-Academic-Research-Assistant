import os
import re
import html
import time
import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPENALEX_URL = "https://api.openalex.org/works"

OUTPUT_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "papers_metadata.csv"
)

# Number of papers requested from OpenAlex before filtering/ranking
SEARCH_RESULTS = 30

# Number of final papers saved
FINAL_RESULTS = 15


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Normalize text for duplicate detection and relevance scoring.
    """
    if not text:
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def safe_str(value):
    """Coerce any API field to a clean string; None/NaN become ""."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(safe_str(v) for v in value if safe_str(v))
    text = str(value).strip()
    return "" if text.casefold() in {"nan", "none", "nat"} else text


def safe_float(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default  # NaN guard


_RECORD_TEXT_FIELDS = (
    "openalex_id", "title", "authors", "doi", "url", "pdf_url",
    "abstract", "source_database", "discovery_status",
    "download_status", "processing_status", "relevance_category",
)


def sanitize_paper_record(paper):
    """Return a copy with every known field coerced to a safe type.

    OpenAlex/Crossref records often carry None for doi/pdf_url/year/
    authors/abstract. Sanitizing at ingestion means downstream regex
    and text cleaning never receive None, however many papers the
    user selects.
    """
    rec = dict(paper) if isinstance(paper, dict) else {}
    for field in _RECORD_TEXT_FIELDS:
        if field in rec:
            rec[field] = safe_str(rec.get(field))
    year = rec.get("year")
    try:
        rec["year"] = int(year) if safe_str(year) else ""
    except (TypeError, ValueError):
        rec["year"] = safe_str(year)
    rec["relevance_score"] = safe_float(rec.get("relevance_score"))
    return rec


def clean_discovery_abstract(text):
    """Remove common OpenAlex/Crossref markup noise without altering wording."""
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"</?jats:[^>]*>", " ", s, flags=re.IGNORECASE)
    s = re.sub(re.escape("[none]") + r"\s*(?:hyphenat\b)?", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    dashes = ":" + chr(8211) + chr(8212) + "-"
    s = re.sub(
        rf"^(?:(?i:abstract)\s*[{dashes}]+\s*|Abstract\s+(?=(?:Recent|This|In|The|We|To|A|An|As|With|Due|Modern|Existing|Despite|While|Because|Although|During|Today|Rapid)\b))",
        "",
        s,
    )
    return s.strip()


def reconstruct_abstract(inverted_index):
    """Reconstruct OpenAlex's position-indexed abstract when one is available."""
    if not isinstance(inverted_index, dict):
        return ""

    positioned_words = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int) and position >= 0:
                positioned_words.setdefault(position, word)

    if not positioned_words:
        return ""

    return clean_discovery_abstract(
        " ".join(
            positioned_words[position]
            for position in sorted(positioned_words)
        )
    )


# ============================================================
# DUPLICATE DETECTION
# ============================================================

def get_title_key(title):
    """
    Creates a normalized title key for duplicate detection.
    """
    return normalize_text(title)


def remove_duplicate_papers(papers):
    """
    Deduplicate records while retaining useful metadata from every source.

    OpenAlex and Crossref frequently return the same work. Keeping only the
    first record can discard an abstract or accessible PDF link from the
    second source, so duplicate records are merged by DOI or normalized title.
    """
    unique_papers = []
    doi_indexes = {}
    title_indexes = {}

    def doi_key(value):
        return re.sub(
            r"^https?://(?:dx\.)?doi\.org/", "", str(value or "").strip(), flags=re.I
        ).rstrip("/").casefold()

    def has_value(value):
        return value is not None and str(value).strip().casefold() not in {"", "nan", "none"}

    for source in papers or []:
        paper = sanitize_paper_record(source)
        title = paper.get("title") or ""
        normalized_title = get_title_key(title)
        normalized_doi = doi_key(paper.get("doi"))
        duplicate_index = (
            doi_indexes.get(normalized_doi) if normalized_doi else None
        )
        if duplicate_index is None and normalized_title:
            duplicate_index = title_indexes.get(normalized_title)

        if duplicate_index is None:
            duplicate_index = len(unique_papers)
            unique_papers.append(paper)
        else:
            existing = unique_papers[duplicate_index]
            for field in (
                "openalex_id", "doi", "url", "pdf_url", "abstract",
                "authors", "year", "open_access", "open_access_status",
                "relevance_score", "relevance_category",
            ):
                if not has_value(existing.get(field)) and has_value(paper.get(field)):
                    existing[field] = paper[field]
            sources = [
                value for value in (existing.get("source_database"), paper.get("source_database"))
                if has_value(value)
            ]
            if sources:
                existing["source_database"] = "; ".join(dict.fromkeys(sources))

        if normalized_doi:
            doi_indexes[normalized_doi] = duplicate_index
        if normalized_title:
            title_indexes[normalized_title] = duplicate_index

    return unique_papers


# ============================================================
# TOPIC RELEVANCE
# ============================================================

def calculate_relevance_score(title, topic):
    """
    Scores title overlap with the requested topic.

    This is a local ranking aid; OpenAlex supplies the underlying search
    relevance and this score does not imply scholarly quality.
    """

    title_text = normalize_text(title)
    topic_text = normalize_text(topic)
    ignored_words = {"a", "an", "and", "for", "in", "of", "on", "the", "to"}
    topic_words = {
        word for word in topic_text.split()
        if len(word) > 2 and word not in ignored_words
    }
    title_words = set(title_text.split())
    score = 12 if topic_text and topic_text in title_text else 0
    score += len(topic_words.intersection(title_words)) * 4
    return score


# ============================================================
# RELEVANCE CATEGORY
# ============================================================

def relevance_category(score):

    if score >= 25:
        return "Highly Relevant"

    if score >= 15:
        return "Relevant"

    if score >= 8:
        return "Supporting"

    return "Low Relevance"


# ============================================================
# SEARCH OPENALEX
# ============================================================

def search_academic_papers(
    topic,
    max_results=SEARCH_RESULTS
):
    topic = str(topic or "").strip()
    if not topic:
        raise ValueError("Research topic cannot be empty.")
    if not isinstance(max_results, int) or max_results < 1:
        raise ValueError("max_results must be a positive integer.")

    params = {

        "search": topic,

        "per-page": min(max_results, 100),

        "sort": "relevance_score:desc"
    }

    mailto = os.environ.get("OPENALEX_MAILTO", "").strip()
    headers = {
        "User-Agent": (
            "RAGAcademicResearchAssistant/1.0"
            + (f" (mailto:{mailto})" if mailto else "")
        )
    }
    if mailto:
        params["mailto"] = mailto

    for attempt in range(3):
        response = requests.get(
            OPENALEX_URL,
            params=params,
            timeout=20,
            headers=headers,
        )
        if getattr(response, "status_code", None) in {429, 502, 503, 504} and attempt < 2:
            time.sleep(1.5 * (attempt + 1))
            continue
        break
    response.raise_for_status()

    data = response.json()

    papers = []

    for work in data.get(
        "results",
        []
    ):

        title = work.get(
            "display_name"
        )

        if not title:
            continue

        publication_year = work.get(
            "publication_year"
        )

        doi = work.get(
            "doi"
        )

        primary_location = (
            work.get(
                "primary_location"
            ) or {}
        )

        landing_page = (
            primary_location.get(
                "landing_page_url"
            )
        )

        pdf_url = (
            primary_location.get(
                "pdf_url"
            )
        )

        open_access_info = (
            work.get(
                "open_access"
            ) or {}
        )

        is_open_access = (
            open_access_info.get(
                "is_oa",
                False
            )
        )

        # ----------------------------------------------------
        # Try best OA location if PDF is unavailable
        # ----------------------------------------------------

        if not pdf_url:

            best_oa_location = (
                work.get(
                    "best_oa_location"
                ) or {}
            )

            pdf_url = (
                best_oa_location.get(
                    "pdf_url"
                )
            )

            if not landing_page:

                landing_page = (
                    best_oa_location.get(
                        "landing_page_url"
                    )
                )

        # ----------------------------------------------------
        # Authors
        # ----------------------------------------------------

        authors = []

        for authorship in work.get(
            "authorships",
            []
        ):

            author = (
                authorship.get(
                    "author"
                ) or {}
            )

            author_name = (
                author.get(
                    "display_name"
                )
            )

            if author_name:

                authors.append(
                    author_name
                )

        # ----------------------------------------------------
        # Paper URL
        # ----------------------------------------------------

        paper_url = (
            landing_page
            or doi
            or work.get("id")
        )

        # ----------------------------------------------------
        # Relevance score
        # ----------------------------------------------------

        relevance_score = (
            calculate_relevance_score(
                title,
                topic
            )
        )

        papers.append({

            "openalex_id": work.get("id", ""),

            "title": title,

            "authors": ", ".join(
                authors
            ),

            "year": publication_year,

            "doi": doi,

            "url": paper_url,

            "open_access": is_open_access,

            "pdf_url": pdf_url,

            "abstract": reconstruct_abstract(
                work.get("abstract_inverted_index")
            ),

            "discovery_status": "metadata_discovered",
            "download_status": "not_downloaded_by_discovery",
            "processing_status": "not_processed_by_discovery",

            "relevance_score":
                relevance_score,

            "relevance_category":
                relevance_category(
                    relevance_score
                )

        })

    return papers


# ============================================================
# SORT AND FILTER
# ============================================================

def rank_papers(
    papers,
    final_results=FINAL_RESULTS
):

    # --------------------------------------------------------
    # Remove duplicates first
    # --------------------------------------------------------

    unique_papers = (
        remove_duplicate_papers(
            papers
        )
    )

    # --------------------------------------------------------
    # Sort by relevance
    # --------------------------------------------------------

    def _rank_key(paper):
        try:
            year_num = int(paper.get("year") or 0)
        except (TypeError, ValueError):
            year_num = 0
        return (safe_float(paper.get("relevance_score")), year_num)

    unique_papers.sort(key=_rank_key, reverse=True)

    # --------------------------------------------------------
    # Keep final number
    # --------------------------------------------------------

    return unique_papers[
        :final_results
    ]


def search_crossref_papers(topic, max_results=SEARCH_RESULTS):
    """Search Crossref works and return the shared scholarly metadata shape."""
    topic = str(topic or "").strip()
    if not topic:
        raise ValueError("Research topic cannot be empty.")
    if not isinstance(max_results, int) or max_results < 1:
        raise ValueError("max_results must be a positive integer.")

    mailto = os.environ.get("OPENALEX_MAILTO", "").strip()
    response = requests.get(
        "https://api.crossref.org/works",
        params={"query": topic, "rows": min(max_results, 100), **({"mailto": mailto} if mailto else {})},
        timeout=20,
        headers={"User-Agent": "RAGAcademicResearchAssistant/1.0" + (f" (mailto:{mailto})" if mailto else "")},
    )
    response.raise_for_status()
    payload = response.json().get("message", {})
    papers = []

    for work in payload.get("items", []):
        titles = work.get("title") or []
        title = titles[0].strip() if titles and isinstance(titles[0], str) else ""
        if not title:
            continue
        authors = []
        for author in work.get("author", []):
            name = " ".join(str(author.get(key, "")).strip() for key in ("given", "family")).strip()
            if name:
                authors.append(name)
        date_parts = (
            work.get("published-print", {}).get("date-parts")
            or work.get("published-online", {}).get("date-parts")
            or work.get("created", {}).get("date-parts")
            or []
        )
        year = date_parts[0][0] if date_parts and date_parts[0] else None
        doi = str(work.get("DOI") or "").strip()
        abstract = re.sub(r"<[^>]+>", " ", html.unescape(str(work.get("abstract") or "")))
        abstract = re.sub(r"\s+", " ", abstract).strip()
        links = work.get("link") or []
        pdf_url = next(
            (link.get("URL") for link in links if "pdf" in str(link.get("content-type", "")).lower()),
            None,
        )
        url = work.get("URL") or (f"https://doi.org/{doi}" if doi else "")
        score = calculate_relevance_score(title, topic)
        papers.append({
            "openalex_id": "",
            "title": title,
            "authors": ", ".join(authors),
            "year": year,
            "doi": f"https://doi.org/{doi}" if doi else "",
            "url": url,
            "open_access": None,
            "open_access_status": "not_verified_by_crossref_search",
            "pdf_url": pdf_url,
            "abstract": abstract,
            "discovery_status": "metadata_discovered",
            "download_status": "not_downloaded_by_discovery",
            "processing_status": "not_processed_by_discovery",
            "relevance_score": score,
            "relevance_category": relevance_category(score),
            "source_database": "Crossref",
        })
    return papers


def lookup_crossref_doi(doi):
    """Resolve a DOI through Crossref and return the indexed bibliographic fields."""
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", str(doi or "").strip(), flags=re.I)
    if not doi:
        raise ValueError("A DOI is required for Crossref verification.")
    mailto = os.environ.get("OPENALEX_MAILTO", "").strip()
    response = requests.get(
        f"https://api.crossref.org/works/{requests.utils.quote(doi, safe='')}",
        timeout=15,
        headers={"User-Agent": "RAGAcademicResearchAssistant/1.0" + (f" (mailto:{mailto})" if mailto else "")},
    )
    response.raise_for_status()
    work = response.json().get("message", {})
    titles = work.get("title") or []
    date_parts = (
        work.get("published-print", {}).get("date-parts")
        or work.get("published-online", {}).get("date-parts")
        or work.get("created", {}).get("date-parts")
        or []
    )
    return {
        "doi": str(work.get("DOI") or ""),
        "title": titles[0] if titles else "",
        "authors": [
            " ".join(str(author.get(key, "")).strip() for key in ("given", "family")).strip()
            for author in work.get("author", [])
        ],
        "year": date_parts[0][0] if date_parts and date_parts[0] else None,
        "source": "Crossref",
    }


def search_across_sources(topic, max_results=SEARCH_RESULTS):
    """Search OpenAlex and Crossref independently, preserving partial results."""
    errors = []
    found = []
    for label, searcher in (
        ("OpenAlex", search_academic_papers),
        ("Crossref", search_crossref_papers),
    ):
        try:
            records = searcher(topic, max_results=max_results)
            for record in records:
                record.setdefault("source_database", label)
            found.extend(records)
        except requests.RequestException as error:
            errors.append(f"{label}: {error}")
    if not found and errors:
        raise requests.RequestException("; ".join(errors))
    return rank_papers(found, final_results=max_results), errors


# ============================================================
# SAVE METADATA
# ============================================================

def save_paper_metadata(
    papers
):

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    metadata_records = []

    for number, paper in enumerate(
        papers,
        start=1
    ):

        metadata_records.append({

            "paper_number":
                number,

            "title":
                paper["title"],

            "authors":
                paper["authors"],

            "year":
                paper["year"],

            "doi":
                paper["doi"],

            "paper_url":
                paper["url"],

            "open_access":
                paper["open_access"],

            "pdf_url":
                paper["pdf_url"],

            "openalex_id":
                paper.get("openalex_id", ""),

            "abstract":
                paper.get("abstract", ""),

            "discovery_status":
                paper.get("discovery_status", "metadata_discovered"),

            "download_status":
                paper.get("download_status", "not_downloaded_by_discovery"),

            "processing_status":
                paper.get("processing_status", "not_processed_by_discovery"),

            "relevance_score":
                paper[
                    "relevance_score"
                ],

            "relevance_category":
                paper[
                    "relevance_category"
                ]

        })

    df = pd.DataFrame(
        metadata_records
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print(
        "\nPaper metadata saved to:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "Total papers saved:",
        len(df)
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(
    papers
):

    print(
        "\n======================================"
    )

    print(
        "ACADEMIC PAPER DISCOVERY"
    )

    print(
        "======================================"
    )

    for number, paper in enumerate(
        papers,
        start=1
    ):

        print(
            f"\n{number}. "
            f"{paper['title']}"
        )

        print(
            f"   Relevance Score: "
            f"{paper['relevance_score']}"
        )

        print(
            f"   Relevance: "
            f"{paper['relevance_category']}"
        )

        print(
            f"   Authors: "
            f"{paper['authors']}"
        )

        print(
            f"   Year: "
            f"{paper['year']}"
        )

        print(
            f"   DOI: "
            f"{paper['doi']}"
        )

        print(
            f"   Open Access: "
            f"{paper['open_access']}"
        )

        print(
            f"   PDF URL: "
            f"{paper['pdf_url']}"
        )

        print(
            f"   Paper Link: "
            f"{paper['url']}"
        )

        print(
            "-" * 70
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    topic = input(
        "\nEnter research topic: "
    ).strip()

    if not topic:

        print(
            "\nResearch topic cannot be empty."
        )

        raise SystemExit

    print(
        "\nSearching academic literature..."
    )

    # --------------------------------------------------------
    # Search more papers initially
    # --------------------------------------------------------

    papers = search_academic_papers(
        topic,
        max_results=SEARCH_RESULTS
    )

    print(
        f"\nOpenAlex returned "
        f"{len(papers)} papers."
    )

    # --------------------------------------------------------
    # Remove duplicates + rank
    # --------------------------------------------------------

    ranked_papers = rank_papers(
        papers,
        final_results=FINAL_RESULTS
    )

    print(
        f"After duplicate removal: "
        f"{len(ranked_papers)} papers retained."
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_paper_metadata(
        ranked_papers
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    display_results(
        ranked_papers
    )

_DISC_CUE_RE = re.compile(
    r"\b(?:propos\w*|method\w*|model\w*|dataset\w*|achiev\w*|accuracy|precision|recall|"
    r"f1|auc|compar\w*|result\w*|evaluat\w*|approach|framework|architect\w*|fine[- ]tun\w*|"
    r"outperform\w*|score\w*)\b|%",
    re.IGNORECASE,
)


def classify_record_type(paper):
    """Heuristic source/venue tag from DOI/URL metadata for literature screening."""
    doi = str((paper or {}).get("doi") or "").lower()
    url = str((paper or {}).get("url") or "").lower()
    blob = f"{doi} {url}"
    if "10.21203/" in blob or "researchsquare" in blob:
        return {"label": "Preprint (Research Square)", "is_preprint": True, "is_book": False, "is_low_priority": False}
    if "10.2139/ssrn" in blob or "ssrn." in blob:
        return {"label": "Preprint (SSRN)", "is_preprint": True, "is_book": False, "is_low_priority": False}
    if "10.48550/arxiv" in blob or "arxiv.org" in blob:
        return {"label": "Preprint (arXiv)", "is_preprint": True, "is_book": False, "is_low_priority": False}
    if any(k in blob for k in ("10.1101/", "10.20944/preprints", "10.31219/")):
        return {"label": "Preprint", "is_preprint": True, "is_book": False, "is_low_priority": False}
    if re.search(r"10\.\d+/97[89]", doi):
        return {"label": "Book (ISBN DOI)", "is_preprint": False, "is_book": True, "is_low_priority": False}
    if "ijsrem" in blob:
        return {"label": "IJSREM (verify indexing)", "is_preprint": False, "is_book": False, "is_low_priority": True}
    for prefix, label in (
        ("10.1109/", "IEEE"), ("10.3390/", "MDPI"), ("10.1007/", "Springer"),
        ("10.1145/", "ACM"), ("10.1016/", "Elsevier"), ("10.1002/", "Wiley"),
        ("10.1080/", "Taylor & Francis"), ("10.1038/", "Nature"),
    ):
        if prefix in doi:
            return {"label": label, "is_preprint": False, "is_book": False, "is_low_priority": False}
    return {"label": "Scholarly record", "is_preprint": False, "is_book": False, "is_low_priority": False}


def _norm_doi_url(doi):
    val = str(doi or "").strip()
    if not val:
        return ""
    return val if val.startswith("http") else (f"https://doi.org/{val}" if val.startswith("10.") else val)


_PEER_VENUE_LABELS = {
    "IEEE", "MDPI", "Springer", "ACM", "Elsevier", "Wiley", "Taylor & Francis", "Nature"
}
_NOISY_BG_RE = re.compile(
    r"\b(?:sensity|obscene|extortion|blackmail\w*|ceo|243,000|victims?)\b",
    re.IGNORECASE,
)
_TIER_RANK = {"High": 3, "Medium": 2, "Low": 1}

_FAST_FIELD_PATTERNS = {
    "Problem": re.compile(
        r"\b(?:problem|threat|serious problems?|misuse|cybercrimes?|identity (?:theft|fraud)|"
        r"misinformation|doubts?|havoc|negative impact|fraudu?lent|cannot capture|"
        r"no consistent method|elud\w*|dodge|arms race|big challenge|significant concern|"
        r"manipulation|blackmail\w*|indistinguishable|error|hallucinat\w*|unreliable)\b",
        re.IGNORECASE,
    ),
    "Objectives": re.compile(
        r"\b(?:aim|objective|purpose|primary aim|this (?:study|paper|research|work) "
        r"(?:aims|presents|proposes|focuses|investigates|conducts|evaluates)|"
        r"we (?:propose|aim|present|focus|compare|investigate)|"
        r"is proposed|motivated by this|in order to evaluate|to overcome this)\b",
        re.IGNORECASE,
    ),
    "Methodology": re.compile(
        r"\b(?:method\w*|approach|framework|architect\w*|fine[- ]tun\w*|transfer learning|"
        r"hybrid|convolutional|cnn|d-cnn|vit|vision transformer|yolo\w*|resnet|inception|"
        r"densenet|vgg\w*|mobilenet\w*|xception|nas-net|lstm|optimizer|adam|"
        r"binary[- ]cross entropy|binary classification|re-scaled|compare and contrast|"
        r"comparative analysis|two approaches|custom cnn|pipeline|algorithm|encoder|"
        r"decoder|transformer|retrieval|rag|rerank\w*|embedding\w*)\b",
        re.IGNORECASE,
    ),
    "Datasets": re.compile(
        r"\b(?:dataset\w*|faceforensics|kaggle|attgan|gdwct|stylegan\w*|stargan\w*|"
        r"benchmark\w*|corpus|test set|evaluation set|reconstruction challenge)\b|"
        r"\b\d[\d,\s]*\s*(?:images|deepfake images|real images|videos|frames|samples|documents|papers)\b",
        re.IGNORECASE,
    ),
    "Metrics / Findings": re.compile(
        r"\b(?:accuracy|precision|recall|f1[- ]?score\w*|auc|roc|mrr|ndcg|faithfulness|"
        r"hit rate|achiev\w*|yields|scores?|outperform\w*|result(?:s)? show\w*|"
        r"we find|we found|high accuracy|fast convergence|improve\w*)\b|%",
        re.IGNORECASE,
    ),
    "Limitations / Gaps": re.compile(
        r"\b(?:limitation\w*|challenge\w*|however|nevertheless|cannot capture|no consistent|"
        r"room for improvement|further investigation|future (?:work|research|direction\w*|stud\w*)|"
        r"arms race|dodge|elud\w*|significant concern|warrants? further|underexplored|"
        r"remains? un(?:clear|explored|solved)|lack of|little research|few studies|"
        r"unable to|fail(?:s|ed)? to|insufficient|large dataset)\b",
        re.IGNORECASE,
    ),
}

_GAP_INDICATOR_RE = re.compile(
    r"\b(?:limitation\w*|however|nevertheless|cannot(?:\s+\w+)?|unable\s+to|"
    r"fail(?:s|ed)?\s+to|struggle\w*|lack(?:s|ing)?\s+(?:of|the|reliability)|"
    r"no consistent|room for improvement|further investigation|warrants?\s+further|"
    r"arms race|dodge|elud\w*|underexplored|remains?\s+un(?:clear|explored|solved)|"
    r"not\s+yet\s+ready|degrade\w*|drops?\s+(?:sharply|significantly)|"
    r"poor\s+(?:generalization|performance)|unseen|inconsistent|"
    r"future\s+(?:work|research|direction\w*)|gap\w*|drawback\w*|shortcoming\w*)\b",
    re.IGNORECASE,
)

_GAP_NOISE_EXCLUDE_RE = re.compile(
    r"\b(?:result(?:s)?\s+(?:show|shows|indicate|demonstrate)|achieves?\s+high\s+accuracy|"
    r"proposed\s+model\s+yields|big\s+challenge\s+and\s+has\s+high\s+demand|"
    r"high\s+demand\s+in\s+digital\s+forensics|nowadays|cybercrime\w*|blackmail\w*|"
    r"preservation\s+of\s+public\s+trust|manipulating\s+public\s+opinion|"
    r"trained\s+using\s+the\s+binary\s+cross[- ]entropy|"
    r"higher\s+accuracy\s+and\s+stability)\b",
    re.IGNORECASE,
)

_GAP_CONTRAST_OVERRIDE_RE = re.compile(
    r"\b(?:however|although|cannot|unable\s+to|fails?\s+to|currently\s+lack|degrades?)\b",
    re.IGNORECASE,
)

_SUP_GLITCH_RE = re.compile(
    r"\b(AttGAN|GDWCT|StarGAN|StyleGAN2?|CycleGAN|BigGAN|ProGAN|FaceForensics|Celeb-DF|DFDC|Deepfakes?)"
    r"([a-d])(?=real|fake|images?|datasets?|and\b|[\s,.;:)\]]|$)"
)


def _clean_sup_artifacts(text):
    s = str(text or "")
    if not s:
        return s
    def _repl(m):
        word = m.group(1)
        end = m.end()
        return f"{word} " if (end < len(s) and s[end].isalpha()) else word
    return _SUP_GLITCH_RE.sub(_repl, s)


_GAP_THEMES = {
    "Cross-dataset / generator generalization": re.compile(
        r"\b(?:cross[- ]dataset|unseen|no consistent|generaliz\w+|arms race|elud\w*|dodge)\b",
        re.IGNORECASE,
    ),
    "Temporal / inter-frame and multimodal coverage": re.compile(
        r"\b(?:inter[- ]frame|temporal|video\w*|audio|voice|multimodal|media streams?)\b",
        re.IGNORECASE,
    ),
    "Evaluation benchmarks and metric consistency": re.compile(
        r"\b(?:benchmark\w*|metric\w*|standardiz\w*|inconsistent|warrants? further)\b",
        re.IGNORECASE,
    ),
    "Dataset scale and training dependency": re.compile(
        r"\b(?:large dataset|reasonable sized|data scarcity|insufficient data|limited dataset)\b",
        re.IGNORECASE,
    ),
    "Adversarial robustness, noise and evasion": re.compile(
        r"\b(?:arms race|dodge|elud\w*|adversarial|noise|noisy|compression|jpeg|evasion|robust\w*)\b",
        re.IGNORECASE,
    ),
    "Security, privacy and real-world misuse": re.compile(
        r"\b(?:security|privacy|prompt injection|data leakage|vulnerability|vulnerabilities)\b",
        re.IGNORECASE,
    ),
}


def compute_priority_info(paper, max_relevance=0):
    """Metadata priority aid (0-22) for screening; not a peer-review quality rating."""
    meta = classify_record_type(paper)
    has_abs = bool(clean_discovery_abstract((paper or {}).get("abstract")))
    has_pdf = str((paper or {}).get("pdf_url") or "").startswith("http")
    rel = safe_float((paper or {}).get("relevance_score"))
    if max_relevance and max_relevance > 0:
        rel_pts = round(10 * min(1.0, rel / float(max_relevance)))
    else:
        rel_pts = 5 if rel > 0 else 0
    abs_pts = 6 if has_abs else 0
    if meta["label"] in _PEER_VENUE_LABELS:
        venue_pts = 4
    elif meta["label"] == "Scholarly record":
        venue_pts = 2
    else:
        venue_pts = 0
    pdf_pts = 2 if has_pdf else 0
    total = rel_pts + abs_pts + venue_pts + pdf_pts

    restricted = meta["is_preprint"] or meta["is_book"] or meta["is_low_priority"]
    if has_abs and not restricted and total >= 18:
        tier = "High"
    elif total >= 12:
        tier = "Medium"
    else:
        tier = "Low"

    reasons = []
    reasons.append("indexed abstract" if has_abs else "no abstract")
    reasons.append(meta["label"])
    if has_pdf:
        reasons.append("PDF URL")
    return {
        "priority_score": total,
        "priority_tier": tier,
        "priority_rank": _TIER_RANK[tier],
        "priority_reason": ", ".join(reasons),
    }


def sort_papers_by_priority(papers):
    """Return a shallow-copied list sorted High -> Medium -> Low priority."""
    items = [sanitize_paper_record(x) for x in (papers or [])]
    if not items:
        return []
    max_rel = max((safe_float(x.get("relevance_score")) for x in items), default=0)

    def _year_num(val):
        try:
            return int(val or 0)
        except (TypeError, ValueError):
            return 0

    enriched = []
    for x in items:
        info = compute_priority_info(x, max_relevance=max_rel)
        x.update(info)
        enriched.append(x)

    enriched.sort(
        key=lambda x: (
            x.get("priority_rank", 1),
            x.get("priority_score", 0),
            safe_float(x.get("relevance_score")),
            _year_num(x.get("year")),
        ),
        reverse=True,
    )
    return enriched


def _split_abstract_sentences(text):
    clean = clean_discovery_abstract(text)
    if not clean:
        return []
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", clean)
    return [
        s.strip() for s in raw
        if len(s.strip()) >= 25 and not s.strip().lower().startswith("keywords")
    ]


def extract_abstract_excerpt(abstract, max_chars=220):
    """Copy method/metric/result sentences directly from a cleaned abstract."""
    sents = _split_abstract_sentences(abstract)
    if not sents:
        return "No indexed abstract returned"
    hits = [
        s for s in sents
        if _DISC_CUE_RE.search(s) and not _NOISY_BG_RE.search(s)
    ]
    picked = " ".join(hits[:2]) if hits else sents[0]
    if len(picked) <= max_chars:
        return picked
    return picked[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."


def build_discovery_rows(papers):
    """Normalize discovered records into priority-aware literature table rows."""
    items = [sanitize_paper_record(p) for p in (papers or [])]
    max_rel = max((safe_float(p.get("relevance_score")) for p in items), default=0)
    rows = []
    for idx, paper in enumerate(items, start=1):
        meta = classify_record_type(paper)
        pr = compute_priority_info(paper, max_relevance=max_rel)
        clean_abs = clean_discovery_abstract(paper.get("abstract"))
        rows.append({
            "index": idx,
            "title": str(paper.get("title") or "Untitled").strip(),
            "authors": str(paper.get("authors") or "Not provided").strip(),
            "year": str(paper.get("year") or "Not provided").strip(),
            "source": str(paper.get("source_database") or "Scholarly index").strip(),
            "record_type": meta["label"],
            "is_preprint": meta["is_preprint"],
            "is_book": meta["is_book"],
            "is_low_priority": meta["is_low_priority"],
            "priority_tier": pr["priority_tier"],
            "priority_score": pr["priority_score"],
            "priority_rank": pr["priority_rank"],
            "priority_reason": pr["priority_reason"],
            "abstract_status": "Indexed" if clean_abs else "Missing",
            "excerpt": extract_abstract_excerpt(clean_abs),
            "clean_abstract": clean_abs,
            "doi": _norm_doi_url(paper.get("doi")),
            "url": str(paper.get("url") or "").strip(),
            "pdf_url": str(paper.get("pdf_url") or "").strip(),
        })
    return rows


def build_discovery_csv_bytes(papers):
    """Serialize discovered literature rows as Excel-friendly UTF-8-SIG CSV."""
    import csv
    import io

    cols = [
        "#", "Priority", "Priority Score", "Title", "Authors", "Year", "Source",
        "Type", "Abstract Status", "Reported Excerpt (from abstract)",
        "DOI", "Record URL", "PDF URL", "Cleaned Abstract",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in build_discovery_rows(papers):
        w.writerow({
            "#": r["index"],
            "Priority": r["priority_tier"],
            "Priority Score": f"{r['priority_score']}/22",
            "Title": r["title"],
            "Authors": r["authors"],
            "Year": r["year"],
            "Source": r["source"],
            "Type": r["record_type"],
            "Abstract Status": r["abstract_status"],
            "Reported Excerpt (from abstract)": r["excerpt"],
            "DOI": r["doi"] or "Not provided",
            "Record URL": r["url"] or "Not provided",
            "PDF URL": r["pdf_url"] or "Not provided",
            "Cleaned Abstract": r["clean_abstract"] or "No indexed abstract returned",
        })
    return buf.getvalue().encode("utf-8-sig")


def build_discovery_markdown(topic, papers):
    """Build a Markdown literature table plus cleaned abstract cards."""
    from datetime import datetime, timezone

    def _cell(val):
        return str(val or "").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()

    rows = build_discovery_rows(papers)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_high = sum(r["priority_tier"] == "High" for r in rows)
    n_abs = sum(r["abstract_status"] == "Indexed" for r in rows)
    n_pdf = sum(bool(r["pdf_url"]) for r in rows)
    out = [
        f"# Literature Discovery Table: {topic or 'Untitled topic'}",
        "",
        f"- **Generated:** {stamp}",
        f"- **Records:** {len(rows)} ({n_high} High priority, {n_abs} with abstract, {n_pdf} with PDF URL)",
        "- **Scope:** Discovered metadata and indexed abstracts only (OpenAlex / Crossref); Priority is a metadata screening aid, not a peer-review quality rating.",
        "",
        "| # | Priority | Title | Authors | Year | Source | Type | Abstract | Reported Excerpt | DOI | PDF URL |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        doi_md = f"[DOI]({r['doi']})" if r["doi"].startswith("http") else _cell(r["doi"] or "Not provided")
        pdf_md = f"[PDF]({r['pdf_url']})" if r["pdf_url"].startswith("http") else "No"
        out.append(
            f"| {r['index']} | {r['priority_tier']} ({r['priority_score']}/22) "
            f"| {_cell(r['title'])} | {_cell(r['authors'])} | {_cell(r['year'])} "
            f"| {_cell(r['source'])} | {_cell(r['record_type'])} | {r['abstract_status']} "
            f"| {_cell(r['excerpt'])} | {doi_md} | {pdf_md} |"
        )
    out.extend(["", "## Detailed Metadata & Indexed Abstracts", ""])
    for r in rows:
        out.extend([
            f"### {r['index']}. {r['title']}",
            f"- **Priority:** {r['priority_tier']} ({r['priority_score']}/22 - {r['priority_reason']})",
            f"- **Authors:** {r['authors']}",
            f"- **Year:** {r['year']} | **Source:** {r['source']} | **Type:** {r['record_type']}",
            f"- **DOI:** {r['doi'] or 'Not provided'}",
            f"- **PDF URL:** {r['pdf_url'] or 'Not provided'}",
            f"- **Indexed abstract:** {r['clean_abstract'] or 'No indexed abstract returned.'}",
            "",
        ])
    return "\n".join(out)


_FAST_RESULT_RE = re.compile(
    r"\b(?:experimental results?|results? (?:show|indicate|demonstrate)|achiev(?:e|es|ed|ing)|"
    r"outperform(?:s|ed|ing)|beating|higher accuracy|scores?\s+(?:relatively\s+)?high|"
    r"auc\s+of|accuracy\s+(?:rate\s+)?of|precision\s+(?:score\s+|of)?\d|"
    r"recall\s+(?:value\s+|of)?\d|f1\s*(?:score)?\s*(?:of|is|=)?\s*\d|"
    r"equal error rate|eer\s+of)\b",
    re.IGNORECASE,
)
_FAST_TRAIN_PLAN_RE = re.compile(
    r"\b(?:trained using|loss function|binary cross[- ]entropy|optimizer|adam optimizer|"
    r"we evaluate each|evaluate each model|is used to train|hyperparameter\w*)\b",
    re.IGNORECASE,
)
_FAST_BG_RE = re.compile(
    r"\b(?:nowadays|increasingly digital|day to day life|big challenge and has high demand|"
    r"high demand in digital forensics|substantial challenges to the integrity|"
    r"preservation of public trust|manipulating public opinion|spreading misinformation|"
    r"celebrity fake|cybercrime\w*|blackmail\w*|become a critical research area|"
    r"growing sophistication|highlights the complexities and challenges)\b",
    re.IGNORECASE,
)
_FAST_REAL_LIMIT_RE = re.compile(
    r"\b(?:however|although|currently lack|lack(?:s|ing)?\s+the\s+|limited\s+(?:by|to)|"
    r"limitation\w*|struggle\w*|fails?\s+to|cannot|unable\s+to|shortcoming\w*|drawback\w*|"
    r"degrade\w*|drops?\s+(?:sharply|significantly)|poor\s+(?:generalization|performance)|"
    r"warrants?\s+further|further\s+(?:investigation|work|research)|"
    r"future\s+(?:work|research|direction)|not\s+yet\s+ready|remains?\s+a\s+challenge|"
    r"unseen|cross[- ]dataset|generaliz\w+\s+to)\b",
    re.IGNORECASE,
)
_FAST_STRONG_LIMIT_RE = re.compile(
    r"\b(?:however|although|currently lack|limitation\w*|degrade\w*|drops?\s+sharply|"
    r"fails?\s+to|shortcoming\w*|drawback\w*|warrants?\s+further|future\s+(?:work|research))\b",
    re.IGNORECASE,
)
_FAST_FINDING_CONCL_RE = re.compile(
    r"\b(?:these insights imply|findings suggest|our findings|conclude\w*|"
    r"demonstrates? higher|currently lack the reliability|hold promise)\b",
    re.IGNORECASE,
)
_FAST_ARCH_RE = re.compile(
    r"\b(?:we implement|we train|we follow|is fine[- ]tuned|fine[- ]tuned|hybrid|"
    r"vit|yolov\d|d-cnn|vgg16|mobilenet|resnet|efficientnet\w*|cnn|cnns|lstm|"
    r"dinov2|aimv2|openclip|adam|binary cross[- ]entropy|bce|binary classification|"
    r"ensemble|re-scaled|trained using)\b",
    re.IGNORECASE,
)


def _pick_fast_field(sents, field_name, used_idxs=None, max_sents=2):
    if not sents:
        return [], "Not available (no indexed abstract)"
    pat = _FAST_FIELD_PATTERNS[field_name]
    blocked = set(used_idxs or ())
    cands = []
    for i, s in enumerate(sents):
        if i in blocked:
            continue
        if field_name == "Metrics / Findings":
            if _NOISY_BG_RE.search(s):
                continue
            has_num_metric = bool(re.search(
                r"\d+(?:\.\d+)?\s*%|\b(?:auc|eer|f1|precision|recall|accuracy)\b[^.]{0,25}\b\d",
                s, re.IGNORECASE,
            ))
            if _FAST_TRAIN_PLAN_RE.search(s) and not has_num_metric:
                continue
            if not has_num_metric and not _FAST_RESULT_RE.search(s) and not _FAST_FINDING_CONCL_RE.search(s):
                continue
        elif field_name == "Problem":
            if _FAST_RESULT_RE.search(s) or _FAST_TRAIN_PLAN_RE.search(s) or _FAST_FINDING_CONCL_RE.search(s):
                continue
        elif field_name == "Methodology":
            if _FAST_RESULT_RE.search(s) and not _FAST_TRAIN_PLAN_RE.search(s):
                continue
            if _FAST_FINDING_CONCL_RE.search(s):
                continue
            if _FAST_BG_RE.search(s) and not _FAST_ARCH_RE.search(s):
                continue
            if not _FAST_ARCH_RE.search(s) and not _FAST_TRAIN_PLAN_RE.search(s):
                continue
        elif field_name == "Objectives":
            if _FAST_RESULT_RE.search(s) or _FAST_TRAIN_PLAN_RE.search(s) or _FAST_FINDING_CONCL_RE.search(s):
                continue
            if _FAST_BG_RE.search(s):
                continue
        elif field_name == "Datasets":
            if _FAST_RESULT_RE.search(s) and not re.search(
                r"\b(?:we use the|dataset based on|assembled benchmark)\b", s, re.IGNORECASE
            ):
                continue
            if _FAST_BG_RE.search(s):
                continue
        elif field_name == "Limitations / Gaps":
            if _FAST_RESULT_RE.search(s) and not _FAST_REAL_LIMIT_RE.search(s):
                continue
            if not _FAST_REAL_LIMIT_RE.search(s):
                continue
            if _FAST_BG_RE.search(s) and not _FAST_STRONG_LIMIT_RE.search(s):
                continue

        hits = len(pat.findall(s))
        if field_name == "Metrics / Findings" and not hits:
            if _FAST_RESULT_RE.search(s) or _FAST_FINDING_CONCL_RE.search(s):
                hits = 1
        elif field_name == "Limitations / Gaps" and not hits:
            if _FAST_REAL_LIMIT_RE.search(s):
                hits = 1
        elif field_name == "Methodology" and not hits:
            if _FAST_ARCH_RE.search(s) or _FAST_TRAIN_PLAN_RE.search(s):
                hits = 1
        if not hits:
            continue

        bonus = 0.0
        penalty = 0.0
        if field_name == "Metrics / Findings":
            if re.search(r"\d+(?:\.\d+)?\s*%|\b0\.\d+", s):
                bonus += 2.5
            if _FAST_RESULT_RE.search(s):
                bonus += 1.5
            if _FAST_FINDING_CONCL_RE.search(s):
                bonus += 1.0
        elif field_name == "Methodology":
            if _FAST_ARCH_RE.search(s):
                bonus += 2.5
            if _FAST_TRAIN_PLAN_RE.search(s):
                bonus += 1.5
            if re.search(r"\b(?:warrants? further|in line with prior)\b", s, re.IGNORECASE):
                penalty += 2.0
        elif field_name == "Problem":
            if _FAST_BG_RE.search(s):
                bonus += 1.5
        elif field_name == "Objectives":
            if re.search(
                r"\b(?:primary aim|aim of|objective|purpose of|this study (?:presents|conducts|proposes)|"
                r"zero[- ]shot evaluation|in this paper, we|we introduce|we propose)\b",
                s, re.IGNORECASE,
            ):
                bonus += 2.0
        elif field_name == "Datasets":
            if re.search(
                r"\b(?:df-wild|faceforensics|celeb-df|dfdc|ff\+\+|wilddeepfake|"
                r"dataset based on|assembled benchmark|ieee sp cup)\b",
                s, re.IGNORECASE,
            ):
                bonus += 2.0
        elif field_name == "Limitations / Gaps":
            if _FAST_STRONG_LIMIT_RE.search(s):
                bonus += 2.5

        score = hits + bonus - penalty
        if score <= 0:
            continue
        cands.append((score, -i, i, s))
    if not cands:
        return [], "Not reported in abstract"
    cands.sort(reverse=True)
    chosen = sorted(cands[:max_sents], key=lambda x: x[2])
    return [x[2] for x in chosen], " ".join(x[3] for x in chosen)


def extract_fast_abstract_analysis(papers, topic="", question=""):
    """Extract Problem, Objectives, Methodology, Datasets, Metrics & Gaps from abstracts."""
    from src.research_workflow import (
        AUTHOR_FUTURE_DIRECTION,
        EXPLICIT_GAP,
        paper_id_for_record,
        verify_paper_metadata,
    )

    sorted_input = sort_papers_by_priority(papers)
    max_rel = max((safe_float(p.get("relevance_score")) for p in sorted_input), default=0)

    papers_out = []
    chunks = []
    paper_rows = []
    comparison_rows = []
    explicit_gaps = []
    future_directions = []
    theme_matches = {name: {} for name in _GAP_THEMES}
    errors = []

    field_map_to_comp = (
        ("Objectives", "Objectives"),
        ("Methodology", "Methodology"),
        ("Datasets", "Datasets"),
        ("Metrics / Findings", "Evaluation metrics"),
        ("Metrics / Findings", "Findings"),
        ("Limitations / Gaps", "Limitations"),
    )

    for idx, p in enumerate(sorted_input, start=1):
        try:
            pid = paper_id_for_record(p)
            meta = classify_record_type(p)
            pr = compute_priority_info(p, max_relevance=max_rel)
            clean_abs = _clean_sup_artifacts(clean_discovery_abstract(p.get("abstract")))
            sents = _split_abstract_sentences(clean_abs)
            status = "abstract_only" if clean_abs else "unavailable"
            err_msg = "" if clean_abs else "No indexed abstract was returned by the scholarly index."

            rec = dict(p)
            rec.update({
                "paper_id": pid,
                "title": str(p.get("title") or "Untitled").strip(),
                "abstract": clean_abs,
                "content_status": status,
                "content_error": err_msg,
            })
            papers_out.append(rec)

            chunk = None
            if clean_abs:
                chunk = {
                    "paper_id": pid,
                    "chunk_id": f"{pid}_abstract",
                    "page": 0,
                    "text": clean_abs,
                    "citation": f"[{pid}, abstract]",
                    "title": rec["title"],
                    "content_status": "abstract_only",
                    "content_type": "abstract_only",
                    "doi": _norm_doi_url(p.get("doi")),
                }
                chunks.append(chunk)
            else:
                errors.append(f"{rec['title']}: no indexed abstract available (skipped from text extraction).")

            _used = set()
            f_idxs, metrics_txt = _pick_fast_field(sents, "Metrics / Findings", used_idxs=_used, max_sents=1)
            _used.update(f_idxs)
            m_idxs, meth_txt = _pick_fast_field(sents, "Methodology", used_idxs=_used, max_sents=2)
            _used.update(m_idxs)
            d_idxs, data_txt = _pick_fast_field(sents, "Datasets", used_idxs=_used, max_sents=1)
            _used.update(d_idxs)
            l_idxs, lim_txt = _pick_fast_field(sents, "Limitations / Gaps", used_idxs=_used, max_sents=1)
            _used.update(l_idxs)
            o_idxs, obj_txt = _pick_fast_field(sents, "Objectives", used_idxs=_used, max_sents=1)
            _used.update(o_idxs)
            p_idxs, problem_txt = _pick_fast_field(sents, "Problem", used_idxs=_used, max_sents=1)

            row = {
                "index": idx,
                "paper_id": pid,
                "title": rec["title"],
                "authors": str(p.get("authors") or "Not provided").strip(),
                "year": str(p.get("year") or "Not provided").strip(),
                "source": str(p.get("source_database") or "Scholarly index").strip(),
                "record_type": meta["label"],
                "priority_tier": pr["priority_tier"],
                "priority_score": pr["priority_score"],
                "doi": _norm_doi_url(p.get("doi")),
                "pdf_url": str(p.get("pdf_url") or "").strip(),
                "abstract_status": "Indexed" if clean_abs else "Missing",
                "Problem": problem_txt,
                "Objectives": obj_txt,
                "Methodology": meth_txt,
                "Datasets": data_txt,
                "Metrics / Findings": metrics_txt,
                "Limitations / Gaps": lim_txt,
                "clean_abstract": clean_abs,
            }
            paper_rows.append(row)

            comp = {
                "paper_id": pid,
                "title": rec["title"],
                "content_type": status,
                "Objectives": [],
                "Methodology": [],
                "Models": [],
                "Datasets": [],
                "Evaluation metrics": [],
                "Findings": [],
                "Limitations": [],
            }
            if chunk is not None:
                cite = f"[{pid}, abstract]"
                picked_map = {
                    "Objectives": o_idxs,
                    "Methodology": m_idxs,
                    "Datasets": d_idxs,
                    "Metrics / Findings": f_idxs,
                    "Limitations / Gaps": l_idxs,
                }
                for src_key, dst_key in field_map_to_comp:
                    for si in picked_map[src_key]:
                        comp[dst_key].append({
                            "quote": sents[si],
                            "citation": cite,
                            "evidence": chunk,
                        })
                for si in m_idxs:
                    comp["Models"].append({
                        "quote": sents[si],
                        "citation": cite,
                        "evidence": chunk,
                    })
                for s in sents:
                    if AUTHOR_FUTURE_DIRECTION.search(s):
                        future_directions.append({
                            "quote": s,
                            "evidence": chunk,
                            "citation": cite,
                            "label": "Author-stated future direction phrase in abstract; verify full paper.",
                        })
                    if EXPLICIT_GAP.search(s):
                        explicit_gaps.append({
                            "quote": s,
                            "evidence": chunk,
                            "citation": cite,
                            "label": "Explicit gap phrase in abstract; verify full paper.",
                        })
                    if _GAP_INDICATOR_RE.search(s) and not (
                        _GAP_NOISE_EXCLUDE_RE.search(s) and not _GAP_CONTRAST_OVERRIDE_RE.search(s)
                    ):
                        for theme_name, theme_re in _GAP_THEMES.items():
                            if theme_re.search(s):
                                theme_matches[theme_name].setdefault(
                                    pid, {"citation": cite, "quote": s, "evidence": chunk}
                                )
            comparison_rows.append(comp)

        except Exception as _rec_error:  # one bad record never kills the run
            _bad_title = safe_str((p or {}).get("title")) or f"Paper {idx}"
            errors.append(f"{_bad_title}: skipped during analysis ({_rec_error}).")
            continue

    inferred = []
    synthesized_gaps = []
    used_gap_quotes = set()
    for theme_name, src_map in theme_matches.items():
        if len(src_map) >= 2:
            keys = sorted(src_map)
            chosen_quote = src_map[keys[0]]["quote"]
            for k in keys:
                cand = src_map[k]["quote"]
                norm_cand = re.sub(r"\s+", " ", cand).strip().lower()
                if norm_cand not in used_gap_quotes:
                    chosen_quote = cand
                    break
            used_gap_quotes.add(re.sub(r"\s+", " ", chosen_quote).strip().lower())
            inferred.append({
                "theme": theme_name,
                "label": "Recurring challenge inferred from selected abstracts; full-text verification required",
                "sources": [src_map[k]["evidence"] for k in keys],
                "citation": " ".join(src_map[k]["citation"] for k in keys),
            })
            synthesized_gaps.append({
                "theme": theme_name,
                "kind": "Recurring challenge",
                "count": len(keys),
                "total": sum(r["abstract_status"] == "Indexed" for r in paper_rows),
                "citations": ", ".join(src_map[k]["citation"] for k in keys),
                "evidence": chosen_quote,
            })

    indexed_rows = [r for r in paper_rows if r["abstract_status"] == "Indexed"]
    n_idx = len(indexed_rows)
    if n_idx >= 2:
        no_metrics = [r for r in indexed_rows if r["Metrics / Findings"] == "Not reported in abstract"]
        if no_metrics:
            synthesized_gaps.append({
                "theme": "Incomplete metric reporting in abstracts",
                "kind": "Reporting gap",
                "count": len(no_metrics),
                "total": n_idx,
                "citations": ", ".join(f"[{r['paper_id']}, abstract]" for r in no_metrics),
                "evidence": "These indexed abstracts omit quantitative evaluation scores; inspect full papers.",
            })
        no_datasets = [r for r in indexed_rows if r["Datasets"] == "Not reported in abstract"]
        if no_datasets:
            synthesized_gaps.append({
                "theme": "Dataset details omitted from abstracts",
                "kind": "Reporting gap",
                "count": len(no_datasets),
                "total": n_idx,
                "citations": ", ".join(f"[{r['paper_id']}, abstract]" for r in no_datasets),
                "evidence": "These indexed abstracts omit dataset names or sample counts; inspect full papers.",
            })
        missing_prf = [
            r for r in indexed_rows
            if r["Metrics / Findings"] != "Not reported in abstract"
            and not re.search(r"\b(?:precision|recall|f1|auc|roc)\b", r["clean_abstract"], re.IGNORECASE)
        ]
        if missing_prf:
            synthesized_gaps.append({
                "theme": "Multi-metric comparison gap (missing P/R/F1/AUC)",
                "kind": "Benchmarking gap",
                "count": len(missing_prf),
                "total": n_idx,
                "citations": ", ".join(f"[{r['paper_id']}, abstract]" for r in missing_prf),
                "evidence": "Reported results omit precision/recall/F1/AUC in the abstract, limiting head-to-head comparison.",
            })

    evidence = []
    answer_lines = []
    for r in indexed_rows[:10]:
        cite = f"[{r['paper_id']}, abstract]"
        snippet = r["Metrics / Findings"] if r["Metrics / Findings"] != "Not reported in abstract" else r["Objectives"]
        if snippet in ("Not reported in abstract", "Not available (no indexed abstract)"):
            snippet = extract_abstract_excerpt(r["clean_abstract"], max_chars=240)
        evidence.append({
            "paper_id": r["paper_id"],
            "chunk_id": f"{r['paper_id']}_abstract",
            "page": 0,
            "text": r["clean_abstract"],
            "citation": cite,
            "title": r["title"],
            "content_status": "abstract_only",
            "content_type": "abstract_only",
            "doi": r["doi"],
        })
        answer_lines.append(f"- **{r['title']} ({r['year']}):** {snippet} {cite}")

    answer_text = (
        "\n".join(answer_lines)
        if answer_lines
        else "No indexed abstracts were available among the selected papers."
    )
    gaps_dict = {
        "explicit_gaps": explicit_gaps,
        "future_directions": future_directions,
        "inferred_opportunities": inferred,
    }
    return {
        "topic": topic,
        "question": question,
        "mode": "fast_abstract",
        "papers": papers_out,
        "chunks": chunks,
        "evidence": evidence,
        "answer": answer_text,
        "answer_support": {
            "status": "citations resolve to selected abstracts (fast extraction)",
            "reason": f"Extracted verbatim sentences from {n_idx} indexed abstracts without downloading full PDFs or loading local LLM/reranker models.",
        },
        "answer_grounded": False,
        "comparison": comparison_rows,
        "gaps": gaps_dict,
        "metadata_checks": verify_paper_metadata(papers_out),
        "errors": errors,
        "paper_rows": paper_rows,
        "synthesized_gaps": synthesized_gaps,
        "indexed_count": n_idx,
        "missing_count": len(paper_rows) - n_idx,
    }


def build_fast_analysis_csv_bytes(fast_data):
    """Export selected-paper Problem/Objectives/Methodology/Gaps table as CSV."""
    import csv
    import io

    cols = [
        "#", "Priority", "Title", "Authors", "Year", "Source", "Type",
        "Abstract Status", "Problem", "Objectives", "Methodology",
        "Datasets", "Metrics / Findings", "Limitations / Gaps", "DOI", "PDF URL",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in (fast_data or {}).get("paper_rows", []):
        w.writerow({
            "#": r["index"],
            "Priority": f"{r['priority_tier']} ({r['priority_score']}/22)",
            "Title": r["title"],
            "Authors": r["authors"],
            "Year": r["year"],
            "Source": r["source"],
            "Type": r["record_type"],
            "Abstract Status": r["abstract_status"],
            "Problem": r["Problem"],
            "Objectives": r["Objectives"],
            "Methodology": r["Methodology"],
            "Datasets": r["Datasets"],
            "Metrics / Findings": r["Metrics / Findings"],
            "Limitations / Gaps": r["Limitations / Gaps"],
            "DOI": r["doi"] or "Not provided",
            "PDF URL": r["pdf_url"] or "Not provided",
        })
    return buf.getvalue().encode("utf-8-sig")


def build_fast_analysis_markdown(topic, fast_data):
    """Export selected-paper structured analysis and synthesized gaps as Markdown."""
    from datetime import datetime, timezone

    def _cell(val):
        return str(val or "").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()

    rows = (fast_data or {}).get("paper_rows", [])
    sgaps = (fast_data or {}).get("synthesized_gaps", [])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = [
        f"# Selected-Paper Research Analysis: {topic or 'Untitled topic'}",
        "",
        f"- **Generated:** {stamp}",
        f"- **Selected papers:** {len(rows)} ({fast_data.get('indexed_count', 0)} with indexed abstract, {fast_data.get('missing_count', 0)} missing abstract)",
        "- **Scope:** Fast abstract-based extraction (preliminary screening); verify final manuscript claims against full-text PDFs.",
        "",
        "## Structured Comparison (Problem, Objectives, Methodology, Gaps)",
        "",
        "| # | Priority | Paper (Year) | Problem | Objectives | Methodology | Datasets | Metrics / Findings | Limitations / Gaps | DOI |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        doi_md = f"[DOI]({r['doi']})" if r["doi"].startswith("http") else "Not provided"
        out.append(
            f"| {r['index']} | {r['priority_tier']} ({r['priority_score']}/22) "
            f"| {_cell(r['title'])} ({_cell(r['year'])}) | {_cell(r['Problem'])} "
            f"| {_cell(r['Objectives'])} | {_cell(r['Methodology'])} | {_cell(r['Datasets'])} "
            f"| {_cell(r['Metrics / Findings'])} | {_cell(r['Limitations / Gaps'])} | {doi_md} |"
        )
    out.extend(["", "## Synthesized Research Gaps", ""])
    if sgaps:
        for g in sgaps:
            out.append(
                f"- **{g['theme']}** ({g['kind']}, {g['count']}/{g['total']} indexed papers): "
                f"{g['evidence']} -- *{g['citations']}*"
            )
    else:
        out.append("- No recurring gap pattern met the multi-paper threshold across these abstracts.")
    exp_gaps = ((fast_data or {}).get("gaps") or {}).get("explicit_gaps", [])
    if exp_gaps:
        out.extend(["", "### Explicit Gap Phrases in Abstracts", ""])
        for eg in exp_gaps:
            out.append(f"- {eg['quote']} {eg['citation']}")
    fut_dirs = ((fast_data or {}).get("gaps") or {}).get("future_directions", [])
    if fut_dirs:
        out.extend(["", "### Author-Stated Future Directions in Abstracts", ""])
        for fd in fut_dirs:
            out.append(f"- {fd['quote']} {fd['citation']}")
    return "\n".join(out)
