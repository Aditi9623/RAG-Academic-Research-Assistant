from pathlib import Path

path = Path("src/paper_drafter.py")
source = path.read_text(encoding="utf-8")

start_marker = "    # Identify recurring terms across distinct papers for cautious review.\n"
end_marker = "    # Do not turn a collection of excerpts into a fabricated abstract,\n"

if source.count(start_marker) != 1 or source.count(end_marker) != 1:
    raise SystemExit("Patch stopped: expected markers not found exactly once.")

start = source.index(start_marker)
end = source.index(end_marker, start)

replacement = r'''    # Identify specific research themes supported by distinct papers.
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

'''

updated = source[:start] + replacement + source[end:]
path.write_text(updated, encoding="utf-8")
print("Research-theme classifier patch applied.")
