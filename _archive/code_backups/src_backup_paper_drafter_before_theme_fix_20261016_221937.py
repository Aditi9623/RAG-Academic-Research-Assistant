"""Build a citation-linked evidence outline without inventing paper prose."""

import re


REQUESTED_SECTIONS = (
    "Abstract",
    "Keywords",
    "Introduction",
    "Literature review",
    "Author-stated research gaps",
    "Author-stated challenges",
    "Author-stated future directions",
    "Cross-paper interpretations (researcher review required)",
    "Proposed methodology",
    "Conclusion",
)

_GAP_PATTERN = re.compile(
    r"\b(?:research gap|gap in (?:the )?(?:literature|research)|"
    r"underexplored|unexplored|few studies|little research|"
    r"not been studied|remains unclear|lacking (?:a )?(?:systematic )?)\b",
    re.IGNORECASE,
)
_DIRECTION_PATTERN = re.compile(
    r"\b(?:future (?:work|research|direction|trend)|further research|"
    r"should be explored|merits further investigation)\b",
    re.IGNORECASE,
)
_CHALLENGE_PATTERN = re.compile(
    r"\b(?:challenge|limitation|drawback|noise|contradictory|robustness|"
    r"scaling law|production[- ]ready|remain(?:s)? uncertain|"
    r"open question|retrieval efficiency|document recall)\b",
    re.IGNORECASE,
)
_LITERATURE_PATTERN = re.compile(
    r"\b(?:rag|retrieval|generation|survey|review|method|approach|"
    r"evaluation|system|model)\b",
    re.IGNORECASE,
)
_INTRODUCTION_PATTERN = re.compile(
    r"\b(?:rag|retrieval-augmented generation|research|language model|"
    r"knowledge base|question answering)\b",
    re.IGNORECASE,
)
_CONCLUSION_PATTERN = re.compile(
    r"\b(?:conclud\w*|in summary|overall|these findings|this study shows)\b",
    re.IGNORECASE,
)
_METHODOLOGY_PATTERN = re.compile(
    r"\b(?:we propose|our method|methodology|experimental setup|"
    r"research design|we evaluate|we use|we employ)\b",
    re.IGNORECASE,
)


def _clean(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _source_label(item):
    fields = [
        ("Source", _clean(item.get("title")) or "Untitled paper"),
        ("Paper ID", _clean(item.get("paper_id")) or "Unknown"),
        ("Page", _clean(item.get("page", item.get("page_number"))) or "Unknown"),
    ]
    for key, label in (
        ("authors", "Authors"),
        ("year", "Year"),
        ("chunk_id", "Chunk ID"),
        ("doi", "DOI"),
        ("paper_url", "URL"),
    ):
        value = _clean(item.get(key))
        if value:
            fields.append((label, value))
    return "[" + "; ".join(f"{key}: {value}" for key, value in fields) + "]"


def _unique_evidence(evidence):
    unique = []
    seen = set()
    for item in evidence:
        if not isinstance(item, dict):
            continue
        text = _clean(item.get("text"))
        if not text:
            continue
        key = (
            _clean(item.get("paper_id")),
            _clean(item.get("page", item.get("page_number"))),
            _clean(item.get("chunk_id")),
            text.casefold(),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append((item, text))
    return unique


def build_paper_draft(topic, evidence):
    """Return an explicitly partial, evidence-only paper outline."""
    topic = _clean(topic)
    if not topic:
        raise ValueError("A research topic is required.")

    evidence_items = _unique_evidence(evidence or [])
    if not evidence_items:
        return {
            "title": topic,
            "sections": {
                section: []
                for section in REQUESTED_SECTIONS
            },
            "references": [],
            "missing_sections": list(REQUESTED_SECTIONS),
            "evidence_count": 0,
            "source_count": 0,
        }

    section_patterns = {
        "Introduction": _INTRODUCTION_PATTERN,
        "Literature review": _LITERATURE_PATTERN,
        "Author-stated research gaps": _GAP_PATTERN,
        "Author-stated challenges": _CHALLENGE_PATTERN,
        "Author-stated future directions": _DIRECTION_PATTERN,
        "Proposed methodology": _METHODOLOGY_PATTERN,
        "Conclusion": _CONCLUSION_PATTERN,
    }
    sections = {section: [] for section in REQUESTED_SECTIONS}
    references = {}

    for item, text in evidence_items:
        citation = _source_label(item)
        rendered = f'- "{text}" {citation}'
        for section, pattern in section_patterns.items():
            if pattern.search(text):
                sections[section].append(rendered)

        reference_key = (
            _clean(item.get("paper_id")),
            _clean(item.get("doi")),
            _clean(item.get("title")),
        )
        if reference_key not in references:
            details = [
                _clean(item.get("authors")),
                _clean(item.get("year")),
                _clean(item.get("title")) or "Untitled paper",
            ]
            reference = ". ".join(part for part in details if part)
            doi = _clean(item.get("doi"))
            url = _clean(item.get("paper_url"))
            if doi:
                reference += f". DOI: {doi}"
            elif url:
                reference += f". URL: {url}"
            references[reference_key] = reference


    # Identify recurring terms across distinct papers for cautious review.
    stop_words = {
        "about", "after", "again", "also", "among", "been", "being",
        "between", "could", "does", "each", "from", "have", "into",
        "more", "most", "other", "over", "such", "than", "that",
        "their", "them", "then", "there", "these", "they", "this",
        "through", "under", "using", "very", "were", "what", "when",
        "where", "which", "while", "with", "would", "study", "paper",
        "papers", "research", "results", "approach", "method", "methods",
    }
    term_to_papers = {}
    for item, text in evidence_items:
        paper_id = _clean(item.get("paper_id"))
        if not paper_id or paper_id.casefold() == "unknown":
            continue
        terms = {
            term.casefold()
            for term in re.findall(r"\b[a-zA-Z][a-zA-Z-]{4,}\b", text)
            if term.casefold() not in stop_words
        }
        for term in terms:
            term_to_papers.setdefault(term, set()).add(paper_id)

    recurring_terms = [
        term
        for term, paper_ids in sorted(
            term_to_papers.items(),
            key=lambda pair: (-len(pair[1]), pair[0]),
        )
        if len(paper_ids) >= 2
    ][:4]

    if recurring_terms:
        supporting_items = []
        supporting_papers = set()
        for item, text in evidence_items:
            paper_id = _clean(item.get("paper_id"))
            if (
                paper_id
                and paper_id.casefold() != "unknown"
                and paper_id not in supporting_papers
                and any(
                    re.search(
                        r"\b" + re.escape(term) + r"\b",
                        text,
                        re.IGNORECASE,
                    )
                    for term in recurring_terms
                )
            ):
                supporting_items.append(_source_label(item))
                supporting_papers.add(paper_id)

        if len(supporting_papers) >= 2:
            sections[
                "Cross-paper interpretations (researcher review required)"
            ].append(
                "- **Cross-paper observation (requires researcher review):** "
                "The selected evidence from multiple papers repeatedly "
                "mentions these concepts: "
                + ", ".join(recurring_terms)
                + ". This indicates a shared focus in the selected evidence; "
                "it does not establish that the papers agree on their findings. "
                + "Supporting sources: "
                + " ".join(supporting_items)
            )

    # Do not turn a collection of excerpts into a fabricated abstract,
    # keyword list, methodology, or conclusion.
    for section in ("Abstract", "Keywords"):
        sections[section] = []

    missing_sections = [
        section for section, points in sections.items() if not points
    ]
    source_keys = {
        (_clean(item.get("paper_id")), _clean(item.get("doi")))
        for item, _ in evidence_items
    }

    return {
        "title": topic,
        "sections": sections,
        "references": list(references.values()),
        "missing_sections": missing_sections,
        "evidence_count": len(evidence_items),
        "source_count": len(source_keys),
    }
