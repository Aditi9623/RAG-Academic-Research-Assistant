"""Assemble a topic-based report from traceable discovered-paper evidence."""

COMPARISON_FIELDS = (
    "Objectives",
    "Methodology",
    "Models",
    "Datasets",
    "Evaluation metrics",
    "Findings",
    "Limitations",
)


def _citation_text(passage):
    return str(passage.get("citation") or "[citation unavailable]").strip()


def _doi_link(doi):
    value = str(doi or "").strip()
    if not value:
        return ""
    if not value.startswith("http"):
        value = f"https://doi.org/{value}"
    return value


def build_topic_research_report(analysis):
    """Return a Markdown report containing only supplied metadata/evidence.

    Candidate research questions are explicitly presented as system suggestions
    derived from quoted author statements, never as author-stated questions.
    """
    topic = str(analysis.get("topic") or "Research topic").strip()
    papers = analysis.get("papers") or []
    comparison = analysis.get("comparison") or []
    gaps = analysis.get("gaps") or {}
    draft = analysis.get("draft") or {"sections": {}, "references": []}
    chunks = analysis.get("chunks") or []

    full_text = sum(item.get("content_status") == "full_text_pdf" for item in papers)
    abstracts = sum(item.get("content_status") == "indexed_abstract" for item in papers)
    unavailable = sum(item.get("content_status") == "unavailable" for item in papers)
    lines = [
        f"# Research report: {topic}",
        "",
        "> Evidence summary of selected scholarly records. Full-text PDFs and indexed abstracts are identified separately; unsupported details are left unavailable.",
        "",
        "## 1. Research overview and literature synthesis",
        "",
        f"The selected source set contains {len(papers)} records: {full_text} with extractable full-text PDFs, {abstracts} analyzed from indexed abstracts, and {unavailable} without usable text. The current report uses {len(chunks)} evidence chunks.",
        "",
    ]
    answer = str(analysis.get("answer") or "").strip()
    if answer:
        lines.extend(["### Evidence-grounded synthesis", "", answer, ""])
        support = analysis.get("answer_support") or {}
        if support.get("reason"):
            lines.extend([f"Support review: {support['reason']}", ""])
    else:
        lines.extend(["The selected sources did not yield a synthesis answer.", ""])

    lines.extend(["## 2. Relevant academic papers", ""])
    if not papers:
        lines.extend(["No scholarly records were selected.", ""])
    for paper in papers:
        title = str(paper.get("title") or "Title unavailable")
        authors = str(paper.get("authors") or "Authors unavailable")
        year = str(paper.get("year") or "Year unavailable")
        content_status = str(paper.get("content_status") or "content unavailable")
        rec_pid = str(paper.get("paper_id") or "").strip()
        comparison_row = next(
            (row for row in comparison if rec_pid and str(row.get("paper_id") or "").strip() == rec_pid),
            None,
        )
        if comparison_row is None:
            comparison_row = next(
                (row for row in comparison if row.get("title") == title), {}
            )
        paper_id = str(
            comparison_row.get("paper_id")
            or paper.get("paper_id")
            or paper.get("openalex_id")
            or "ID unavailable"
        )
        doi = _doi_link(paper.get("doi"))
        doi_text = f" | [DOI / source record]({doi})" if doi else " | DOI unavailable"
        lines.append(f"- **{title}**  -  {authors} ({year}); `{paper_id}`; evidence level: `{content_status}`{doi_text}")
    lines.append("")

    lines.extend(["## 3. Paper-wise comparison", ""])
    for row in comparison:
        lines.extend([f"### {row.get('title', 'Untitled paper')} ({row.get('paper_id', 'ID unavailable')}; {row.get('content_type', 'content level unavailable')})", ""])
        for field in COMPARISON_FIELDS:
            passages = row.get(field) or []
            lines.append(f"**{field}:**")
            if passages:
                lines.extend(
                    f'- "{passage.get("quote", "")}" {_citation_text(passage)}'
                    for passage in passages
                )
            else:
                lines.append("- Not reported in the retrieved evidence.")
            lines.append("")
    if not comparison:
        lines.extend(["No paper comparison evidence was retrieved.", ""])

    lines.extend(["## 4. Research gaps reported by authors", ""])
    explicit_gaps = gaps.get("explicit_gaps") or []
    if explicit_gaps:
        lines.extend(f'- "{item.get("quote", "")}" {_citation_text(item)}' for item in explicit_gaps)
    else:
        lines.append("No explicit gap phrase was detected in the selected evidence; this does not establish that the literature has no gaps.")
    lines.extend(["", "## 5. Author-stated future directions", ""])
    future_directions = gaps.get("future_directions") or []
    if future_directions:
        lines.extend(f'- "{item.get("quote", "")}" {_citation_text(item)}' for item in future_directions)
    else:
        lines.append("No explicit future-direction sentence was detected in the selected evidence.")
    lines.append("")

    lines.extend(["## 6. Research questions for researcher review", ""])
    directions = []
    _seen_q = set()
    for item in list(explicit_gaps) + list(future_directions):
        key = (str(item.get("quote", "")).strip().casefold(), _citation_text(item))
        if key not in _seen_q:
            directions.append(item)
            _seen_q.add(key)
    if directions:
        for item in directions:
            lines.append(
                f'- **System-proposed question (not an author-stated question):** '
                f'How might future studies investigate "{item.get("quote", "")}"? '
                f'{_citation_text(item)}'
            )
    else:
        lines.append("No candidate question was generated because no cited gap or future-direction evidence was selected.")
    lines.append("")

    lines.extend(["## 7. Suggested research paper outline", ""])
    sections = draft.get("sections") or {}
    if sections:
        for heading, points in sections.items():
            lines.extend([f"### {heading}", ""])
            lines.extend(points or ["Not drafted: the selected evidence does not directly support this section."])
            lines.append("")
    else:
        lines.extend(["No outline was generated.", ""])

    lines.extend(["## 8. References", ""])
    if papers:
        for paper in papers:
            authors = str(paper.get("authors") or "Authors unavailable")
            year = str(paper.get("year") or "Year unavailable")
            title = str(paper.get("title") or "Title unavailable")
            doi = _doi_link(paper.get("doi"))
            link = f"[DOI]({doi})" if doi else str(paper.get("url") or "Source link unavailable")
            lines.append(f"- {authors} ({year}). *{title}*. {link}.")
    else:
        lines.append("No reference records are available.")
    lines.append("")
    lines.append("Evidence limitation: field extraction and gap detection use transparent sentence/phrase rules; review the quoted context and DOI records before citing. Abstract-level evidence is not full-text analysis.")
    return "\n".join(lines)
