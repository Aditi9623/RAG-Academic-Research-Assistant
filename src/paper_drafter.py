"""Build a citation-linked evidence outline without inventing paper prose."""

import re
from difflib import SequenceMatcher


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
    r"\b(?:research gaps?|gaps? in (?:the )?(?:literature|research)|"
    r"underexplored|unexplored|few studies|little research|"
    r"not been studied|remains unclear|"
    r"lack of (?:a |an )?(?:standardized? |comprehensive |systematic )?"
    r"(?:benchmarks?|metrics?|evaluation|evidence|research|frameworks?)|"
    r"lacking (?:a |an )?(?:systematic |standardized |comprehensive )?"
    r"(?:benchmark\w*|metric\w*|evaluation|evidence|framework\w*|synthesis)|"
    r"absence of (?:standardized? )?(?:benchmarks?|metrics?|evaluation)|"
    r"insufficient (?:research|evidence|evaluation|benchmarks?|metrics?))\b",
    re.IGNORECASE,
)
_DIRECTION_PATTERN = re.compile(
    r"\b(?:future (?:work|research|directions?|trends?|studies)|"
    r"further research|future investigations?|"
    r"should be explored|merits further investigation|"
    r"warrants? further (?:study|research|investigation)|"
    r"remain(?:s)? to be investigated|"
    r"needs? further (?:study|research|evaluation)|"
    r"future work should|"
    r"an area for future (?:work|research|investigation))\b",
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
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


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
    seen_by_source = {}
    for item in evidence:
        if not isinstance(item, dict):
            continue
        text = _clean(item.get("text"))
        if not text:
            continue
        source = (
            _clean(item.get("paper_id"))
            or _clean(item.get("doi"))
            or _clean(item.get("title"))
        )
        normalized = re.sub(r"\W+", " ", text.casefold()).strip()
        prior_texts = seen_by_source.setdefault(source.casefold(), [])
        if any(
            normalized == prior
            or (
                min(len(normalized), len(prior)) >= 80
                and SequenceMatcher(None, normalized, prior).ratio() >= 0.94
            )
            for prior in prior_texts
        ):
            continue
        prior_texts.append(normalized)
        unique.append((item, text))
    return unique


def deduplicate_evidence(evidence):
    """Return unique passages, suppressing near duplicates from the same source."""
    return [item for item, _ in _unique_evidence(evidence)]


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


    # Identify specific research themes supported by distinct papers.
    research_themes = {
        "Evaluation and benchmarks": (
            r"\b(?:benchmark\w*|evaluation metric\w*|evaluation framework\w*|"
            r"evaluat\w+ (?:the )?(?:performance|quality|effectiveness)|"
            r"standardized metric\w*)\b"
        ),
        "Retrieval efficiency and document recall": (
            r"\b(?:retrieval efficiency|retrieval latency|document recall|"
            r"retrieval recall|retrieval cost|retrieval speed|"
            r"efficient retrieval|retrieval performance)\b"
        ),
        "Robustness and noisy retrieval": (
            r"\b(?:robustness|robust to noise|noisy retrieval|"
            r"noisy corpus|contradictory (?:evidence|documents|information)|"
            r"adversarial (?:attack|robustness|input\w*))\b"
        ),
        "Security and privacy": (
            r"\b(?:data security|privacy protection|sensitive information|"
            r"information disclosure|data leakage|prompt injection|"
            r"security vulnerabilit\w*)\b"
        ),
        "Hallucination and factual grounding": (
            r"\b(?:hallucination\w*|factual grounding|grounded generation|"
            r"factual consistency|faithfulness of (?:the )?generation|"
            r"unsupported claims)\b"
        ),
        "Long-context handling": (
            r"\b(?:long.context|long context window\w*|context length|"
            r"extended context|context window limitation\w*)\b"
        ),
    }

    for theme, pattern in research_themes.items():
        supporting_items = []
        supporting_papers = set()

        for item, text in evidence_items:
            paper_id = _clean(item.get("paper_id"))
            if not paper_id or paper_id.casefold() == "unknown":
                continue
            if not re.search(pattern, text, re.IGNORECASE):
                continue
            if paper_id in supporting_papers:
                continue

            supporting_papers.add(paper_id)
            supporting_items.append(_source_label(item))

        if len(supporting_papers) >= 2:
            sections[
                "Cross-paper interpretations (researcher review required)"
            ].append(
                "- **Recurring research theme (requires researcher review):** "
                + theme
                + " appears in selected evidence from at least two distinct "
                "papers. This indicates a recurring topic, not necessarily "
                "agreement between the authors or a proven research gap. "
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


def build_research_paper_draft(topic, comparison, gaps, papers):
    """Create a structured, traceable draft from source quotations only."""
    topic = _clean(topic)
    if not topic:
        raise ValueError("A research topic is required.")

    sections = {
        "Abstract": [],
        "Keywords": [],
        "1. Introduction and objectives": [],
        "2. Literature review and comparison": [],
        "3. Methods and models reported": [],
        "4. Datasets and evaluation": [],
        "5. Findings and limitations": [],
        "6. Explicit research gaps": [],
        "6b. Author-stated future directions": [],
        "7. Potential research opportunities (inferred; review required)": [],
        "8. Conclusion": [],
    }

    field_routes = {
        "Objectives": "1. Introduction and objectives",
        "Methodology": "3. Methods and models reported",
        "Models": "3. Methods and models reported",
        "Datasets": "4. Datasets and evaluation",
        "Evaluation metrics": "4. Datasets and evaluation",
        "Findings": "5. Findings and limitations",
        "Limitations": "5. Findings and limitations",
    }
    used_quotes = {section: set() for section in sections}
    for paper in comparison:
        literature_points = []
        for field, section in field_routes.items():
            for item in paper.get(field, []):
                quote = _clean(item.get("quote", ""))
                citation = _clean(item.get("citation", ""))
                if not quote or not citation or quote.casefold() in used_quotes[section]:
                    continue
                sections[section].append(f'> "{quote}" {citation}')
                used_quotes[section].add(quote.casefold())
                if field in {"Objectives", "Methodology", "Findings", "Limitations"}:
                    literature_points.append(f'> "{quote}" {citation}')
        if literature_points:
            title = _clean(paper.get("title", "Untitled paper"))
            sections["2. Literature review and comparison"].append(
                f"**{title}**\n\n" + "\n\n".join(literature_points)
            )

    for item in gaps.get("explicit_gaps", []):
        quote = _clean(item.get("quote", ""))
        citation = _clean(item.get("citation", ""))
        if quote and citation:
            sections["6. Explicit research gaps"].append(f'> "{quote}" {citation}')

    for item in gaps.get("future_directions", []):
        quote = _clean(item.get("quote", ""))
        citation = _clean(item.get("citation", ""))
        if quote and citation:
            sections["6b. Author-stated future directions"].append(f'> "{quote}" {citation}')

    for item in gaps.get("inferred_opportunities", []):
        theme = _clean(item.get("theme", "Recurring topic"))
        sources = item.get("sources", [])
        def _fmt_p(val, src=None):
            s = _clean(val)
            ct = _clean((src or {}).get("content_status") or (src or {}).get("content_type")).lower()
            if s == "0" and ct in ("abstract_only", "indexed_abstract"):
                return "abstract"
            return f"p. {s}" if s.isdigit() else (s or "Unknown")
        source_labels = " ".join(
            f"[{_clean(source.get('paper_id'))}, {_fmt_p(source.get('page'), source)}]"
            for source in sources
        )
        sections["7. Potential research opportunities (inferred; review required)"].append(
            f"- **Potential opportunity for researcher review:** {theme} recurs "
            f"in limitation or challenge passages from {len(sources)} selected papers. "
            f"This is an interpretation, not an author-stated research gap. {source_labels}"
        )

    for section in ("Abstract", "Keywords", "8. Conclusion"):
        sections[section] = []

    unsupported = [section for section, items in sections.items() if not items]
    bibliography = []
    for paper in papers:
        authors = _clean(paper.get("authors", ""))
        year = _clean(paper.get("year", ""))
        title = _clean(paper.get("title", ""))
        doi = _clean(paper.get("doi", ""))
        url = _clean(paper.get("url", ""))
        reference = ". ".join(part for part in (authors, f"({year})" if year else "", title) if part)
        if doi:
            reference += f". DOI: {doi}"
        elif url:
            reference += f". Available at: {url}"
        if reference:
            bibliography.append(reference)

    return {
        "title": topic,
        "sections": sections,
        "references": list(dict.fromkeys(bibliography)),
        "missing_sections": unsupported,
        "draft_status": "Evidence-based working draft; quoted source material only.",
        "source_count": len(papers),
    }
