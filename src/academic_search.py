import os
import re
import html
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

    return " ".join(
        positioned_words[position]
        for position in sorted(positioned_words)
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

    for source in papers:
        paper = dict(source)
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

    response = requests.get(
        OPENALEX_URL,
        params=params,
        timeout=20,
        headers=headers,
    )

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

    unique_papers.sort(
        key=lambda paper:
            (
                paper.get(
                    "relevance_score",
                    0
                ),

                # Prefer newer papers when
                # relevance is similar
                paper.get(
                    "year",
                    0
                ) or 0
            ),

        reverse=True
    )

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
        headers={"User-Agent": "RAGAcademicResearchAssistant/1.0"},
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
    response = requests.get(
        f"https://api.crossref.org/works/{requests.utils.quote(doi, safe='')}",
        timeout=15,
        headers={"User-Agent": "RAGAcademicResearchAssistant/1.0"},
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
