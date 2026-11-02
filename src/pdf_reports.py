"""Readable, multi-page PDF reports generated with the project's PyMuPDF dependency."""

from datetime import datetime, timezone
import textwrap

import fitz


COMPARISON_FIELDS = ("Objectives", "Methodology", "Models", "Datasets", "Evaluation metrics", "Findings", "Limitations")


def comparison_report_pdf(topic, papers, comparison, gaps, report_title="Academic Paper Comparison"):
    """Create a landscape, per-paper comparison report with evidence locations."""
    doc = fitz.open()
    width, height = 792, 612
    navy, teal, muted = (0.10, 0.19, 0.31), (0.04, 0.45, 0.48), (0.35, 0.39, 0.43)

    def page_with_header(title, subtitle=""):
        page = doc.new_page(width=width, height=height)
        page.draw_rect(fitz.Rect(0, 0, width, 78), color=navy, fill=navy)
        page.insert_text((38, 42), title[:100], fontsize=20, fontname="helv", color=(1, 1, 1))
        if subtitle:
            page.insert_text((38, 64), subtitle[:130], fontsize=9, fontname="helv", color=(0.85, 0.9, 0.94))
        page.insert_text((38, height - 22), "Evidence excerpts are source text; automated field matching requires researcher review.", fontsize=8, color=muted)
        page.insert_text((width - 110, height - 22), f"Page {len(doc)}", fontsize=8, color=muted)
        return page

    page = page_with_header(report_title, f"Topic: {topic} | Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    y = 112
    page.insert_text((38, y), "Analyzed source" if "Single-Paper" in report_title else "Compared sources", fontsize=14, fontname="hebo", color=navy)
    y += 22
    for paper in papers:
        title = str(paper.get("title") or "Title unavailable")
        authors = str(paper.get("authors") or "Authors not supplied")
        year = str(paper.get("year") or "Year not supplied")
        status = str(paper.get("content_status") or "content status unknown")
        text = f"{title} - {authors} ({year}); content: {status}"
        page.insert_textbox(fitz.Rect(42, y, width - 45, y + 28), text, fontsize=10, color=navy)
        y += 32
        doi, url = str(paper.get("doi") or ""), str(paper.get("url") or "")
        link = doi or url
        if link and y < height - 55:
            page.insert_textbox(fitz.Rect(52, y, width - 45, y + 18), link, fontsize=8, color=teal)
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(50, y - 2, width - 45, y + 15), "uri": link if link.startswith("http") else f"https://doi.org/{link}"})
            y += 23
    y += 6
    for row in comparison:
        title = str(row.get("title") or "Paper")
        page = page_with_header(title, f"Paper ID: {row.get('paper_id', 'Unknown')} | Content: {row.get('content_type', 'unknown')}")
        y = 102
        for field in COMPARISON_FIELDS:
            values = row.get(field) or []
            block = [field.upper()]
            if values:
                for item in values:
                    block.append(f'"{item.get("quote", "")}" {item.get("citation", "")}')
            else:
                block.append("Not found in accessible content.")
            for line in block:
                is_label = line == field.upper()
                wrapped = textwrap.wrap(line, width=145) or [""]
                block_height = 18 if is_label else max(28, len(wrapped) * 12 + 8)
                if y + block_height > height - 45:
                    page = page_with_header(title, f"Paper ID: {row.get('paper_id', 'Unknown')} | continued")
                    y = 102
                rect = fitz.Rect(42 if is_label else 54, y, width - 42, y + block_height)
                page.insert_textbox(rect, "\n".join(wrapped), fontsize=10 if is_label else 9, fontname="hebo" if is_label else "helv", color=teal if is_label else navy)
                y += block_height + 4
    page = page_with_header("Research gaps and limitations", "Explicit author statements and inferred opportunities are kept separate.")
    y = 108
    for heading, items in (("Explicit gap phrases detected", gaps.get("explicit_gaps", [])), ("Inferred opportunities - researcher review required", gaps.get("inferred_opportunities", []))):
        page.insert_text((40, y), heading, fontsize=13, fontname="hebo", color=teal)
        y += 22
        if not items:
            items = [{"quote": "No items identified by the current phrase-based screen."}]
        for item in items:
            text = item.get("quote") or item.get("theme", "")
            if item.get("theme"):
                text = f"{item['theme']}: {item.get('label', '')}; sources: {item.get('citation', '')}"
            if item.get("citation") and item.get("quote"):
                text += f" {item['citation']}"
            if y > height - 65:
                page = page_with_header(heading, "continued")
                y = 106
            page.insert_textbox(fitz.Rect(46, y, width - 48, y + 52), text, fontsize=9, color=navy)
            y += 48
        y += 10
    output = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    return output


def draft_report_pdf(draft):
    """Export an evidence-first structured draft as a readable paginated PDF."""
    doc = fitz.open()
    width, height = 612, 792
    page = None
    y = 0

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=width, height=height)
        page.draw_rect(fitz.Rect(0, 0, width, 66), color=(0.10, 0.19, 0.31), fill=(0.10, 0.19, 0.31))
        page.insert_text((38, 39), str(draft.get("title", "Research draft"))[:72], fontsize=17, fontname="hebo", color=(1, 1, 1))
        page.insert_text((38, height - 22), str(draft.get("draft_status", "Evidence-based working draft"))[:100], fontsize=8, color=(0.35, 0.39, 0.43))
        y = 94

    new_page()
    for heading, points in draft.get("sections", {}).items():
        if y > height - 85:
            new_page()
        page.insert_textbox(fitz.Rect(40, y, width - 40, y + 24), str(heading), fontsize=13, fontname="hebo", color=(0.04, 0.45, 0.48))
        y += 28
        paragraphs = points or ["Not drafted: no direct supporting evidence was found."]
        for point in paragraphs:
            wrapped = textwrap.wrap(str(point), width=88) or [""]
            block_height = max(28, len(wrapped) * 12 + 8)
            if y + block_height > height - 48:
                new_page()
            page.insert_textbox(fitz.Rect(46, y, width - 46, y + block_height), "\n".join(wrapped), fontsize=9, color=(0.10, 0.19, 0.31))
            y += block_height + 10
    if draft.get("references"):
        if y > height - 100:
            new_page()
        page.insert_text((40, y + 16), "References", fontsize=13, fontname="hebo", color=(0.04, 0.45, 0.48))
        y += 28
        for reference in draft["references"]:
            wrapped = textwrap.wrap(str(reference), width=88) or [""]
            block_height = max(24, len(wrapped) * 12 + 6)
            if y + block_height > height - 45:
                new_page()
            page.insert_textbox(fitz.Rect(46, y, width - 46, y + block_height), "\n".join(wrapped), fontsize=8, color=(0.10, 0.19, 0.31))
            y += block_height + 6
    data = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    return data
