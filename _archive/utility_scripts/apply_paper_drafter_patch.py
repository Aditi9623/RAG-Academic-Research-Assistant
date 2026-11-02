from pathlib import Path

path = Path("src/paper_drafter.py")
source = path.read_text(encoding="utf-8")

anchor = (
    "    # Do not turn a collection of excerpts into a fabricated abstract,\n"
    "    # keyword list, methodology, or conclusion.\n"
)

addition = r'''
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

'''

if source.count(anchor) != 1:
    raise SystemExit(
        "Patch stopped: insertion point was not found exactly once. "
        "Source file was not changed."
    )

updated = source.replace(anchor, addition + anchor, 1)
path.write_text(updated, encoding="utf-8")
print("Targeted cross-paper observation patch applied.")
