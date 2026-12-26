"""Readable, multi-page PDF reports generated with the project's PyMuPDF dependency."""

from datetime import datetime, timezone
import textwrap

import pymupdf as fitz

def _pdf_safe(value):
    s = str(value or "")
    for old, new in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'"), ("\u2014", "-"), ("\u2013", "-"), ("\u2026", "..."), ("\u2022", "*"), ("\u00a0", " ")):
        s = s.replace(old, new)
    return s.encode("latin-1", "replace").decode("latin-1")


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
                page.insert_textbox(rect, _pdf_safe("\n".join(wrapped)), fontsize=10 if is_label else 9, fontname="hebo" if is_label else "helv", color=teal if is_label else navy)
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
            wrapped = textwrap.wrap(_pdf_safe(text), width=140) or [""]
            block_h = max(22, len(wrapped) * 12 + 8)
            if y + block_h > height - 42:
                page = page_with_header(heading, "continued")
                y = 106
            page.insert_textbox(fitz.Rect(46, y, width - 48, y + block_h), "\n".join(wrapped), fontsize=9, color=navy)
            y += block_h + 6
        y += 10
    output = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    return output


def draft_report_pdf(draft):
    """Export an evidence-first draft with safe multi-page text wrapping."""
    doc = fitz.open()
    width, height = 612, 792
    page = None
    y = 94
    bottom = height - 48
    missing = []

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=width, height=height)
        page.draw_rect(
            fitz.Rect(0, 0, width, 66),
            color=(0.10, 0.19, 0.31),
            fill=(0.10, 0.19, 0.31),
        )
        page.insert_text(
            (38, 39),
            str(draft.get("title", "Research draft"))[:72],
            fontsize=17,
            fontname="hebo",
            color=(1, 1, 1),
        )
        page.insert_text(
            (38, height - 22),
            str(draft.get("draft_status", "Evidence-based working draft"))[:100],
            fontsize=8,
            color=(0.35, 0.39, 0.43),
        )
        y = 94

    def add_lines(lines, fontsize=9, indent=46, line_height=12):
        nonlocal y
        for line in lines:
            if y > bottom:
                new_page()
            page.insert_text(
                (indent, y),
                _pdf_safe(line),
                fontsize=fontsize,
                color=(0.10, 0.19, 0.31),
            )
            y += line_height

    def wrapped_lines(value, width_chars=100):
        result = []
        for raw_line in str(value).splitlines() or [""]:
            result.extend(
                textwrap.wrap(
                    raw_line,
                    width=width_chars,
                    break_long_words=True,
                    break_on_hyphens=True,
                ) or [""]
            )
        return result

    new_page()

    for heading, points in draft.get("sections", {}).items():
        paragraphs = [p for p in (points or []) if str(p).strip()]

        if not paragraphs:
            missing.append(str(heading))
            continue

        if y + 24 > bottom:
            new_page()

        page.insert_text(
            (40, y),
            str(heading)[:110],
            fontsize=13,
            fontname="hebo",
            color=(0.04, 0.45, 0.48),
        )
        y += 24

        for point in paragraphs:
            if y + 12 > bottom:
                new_page()
            add_lines(wrapped_lines(point), fontsize=9, indent=46, line_height=12)
            y += 8

    # Keep unsupported headings together instead of creating empty sections.
    missing = list(dict.fromkeys(
        missing + [str(x) for x in draft.get("missing_sections", [])]
    ))
    if missing:
        if y + 24 > bottom:
            new_page()
        page.insert_text(
            (40, y),
            "Sections requiring completion",
            fontsize=13,
            fontname="hebo",
            color=(0.04, 0.45, 0.48),
        )
        y += 24
        add_lines(wrapped_lines("; ".join(missing)), fontsize=9)

    references = draft.get("references", [])
    if references:
        if y + 24 > bottom:
            new_page()
        page.insert_text(
            (40, y),
            "References",
            fontsize=13,
            fontname="hebo",
            color=(0.04, 0.45, 0.48),
        )
        y += 24

        for reference in references:
            add_lines(wrapped_lines(reference), fontsize=8, indent=46, line_height=11)
            y += 6

    data = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    return data

def _wrap_fitz(text, max_w, fontsize, fontname="helv"):
    """Word-wrap text strictly to max_w using PyMuPDF font metrics."""
    cleaned = _pdf_safe(text)
    if not cleaned.strip():
        return [""]
    out = []
    for para in cleaned.splitlines():
        words = para.split()
        if not words:
            out.append("")
            continue
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            if fitz.get_text_length(cand, fontname=fontname, fontsize=fontsize) <= max_w:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                if fitz.get_text_length(w, fontname=fontname, fontsize=fontsize) <= max_w:
                    cur = w
                else:
                    chunk = ""
                    for ch in w:
                        if chunk and fitz.get_text_length(chunk + ch, fontname=fontname, fontsize=fontsize) > max_w:
                            out.append(chunk)
                            chunk = ch
                        else:
                            chunk += ch
                    cur = chunk
        if cur:
            out.append(cur)
    return out or [""]


def discovery_literature_pdf(topic, papers):
    """Combine discovered records into one landscape PDF: priority table + cards."""
    from src.academic_search import build_discovery_rows

    rows = build_discovery_rows(papers)
    doc = fitz.open()
    try:
        width, height, margin = 792, 612, 32
        navy, teal, muted = (0.10, 0.19, 0.31), (0.04, 0.45, 0.48), (0.35, 0.39, 0.43)
        border, stripe = (0.84, 0.87, 0.90), (0.96, 0.98, 0.99)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        n_high = sum(r["priority_tier"] == "High" for r in rows)
        n_abs = sum(r["abstract_status"] == "Indexed" for r in rows)
        n_pdf = sum(bool(r["pdf_url"]) for r in rows)

        def new_page(title, subtitle=""):
            pg = doc.new_page(width=width, height=height)
            pg.draw_rect(fitz.Rect(0, 0, width, 54), color=navy, fill=navy)
            pg.draw_rect(fitz.Rect(0, 54, width, 56.5), color=teal, fill=teal)
            pg.insert_text(fitz.Point(margin, 25), _pdf_safe(title)[:105], fontsize=13.5, fontname="hebo", color=(1, 1, 1))
            if subtitle:
                pg.insert_text(fitz.Point(margin, 43), _pdf_safe(subtitle)[:130], fontsize=8, fontname="helv", color=(0.86, 0.92, 0.96))
            return 70

        cols = [
            ("#", 20), ("Priority", 50), ("Title", 156), ("Authors", 96), ("Year", 30),
            ("Source / Type", 86), ("Abs", 36), ("PDF", 44), ("DOI", 210),
        ]

        def draw_table_header(pg, y0):
            x = margin
            pg.draw_rect(fitz.Rect(margin, y0, width - margin, y0 + 20), color=navy, fill=navy)
            for label, cw in cols:
                pg.insert_text(fitz.Point(x + 3, y0 + 13), label, fontsize=7.2, fontname="hebo", color=(1, 1, 1))
                x += cw
            return y0 + 20

        sub = f"Topic: {topic or 'Untitled'}  |  Records: {len(rows)}  |  High priority: {n_high}  |  Abstracts: {n_abs}  |  PDF URLs: {n_pdf}  |  {stamp}"
        pg_y = new_page("Literature Discovery Table (High-to-Low Priority)", sub)
        doc[-1].insert_text(
            fitz.Point(margin, pg_y),
            "Scope: Discovered metadata & indexed abstracts only (OpenAlex/Crossref). Priority is a metadata screening aid, not a peer-review rating.",
            fontsize=7.3, fontname="helv", color=muted,
        )
        y = draw_table_header(doc[-1], pg_y + 10)
        if not rows:
            doc[-1].insert_text(fitz.Point(margin + 6, y + 18), "No records matched the current discovery filters.", fontsize=9, fontname="helv", color=muted)
        else:
            for r_idx, r in enumerate(rows):
                cells = [
                    str(r["index"]), f"{r['priority_tier']} {r['priority_score']}/22",
                    r["title"], r["authors"], r["year"],
                    f"{r['source']} | {r['record_type']}",
                    ("Yes" if r["abstract_status"] == "Indexed" else "No"),
                    ("Open PDF" if r["pdf_url"].startswith("http") else "No"),
                    (r["doi"] or "Not provided"),
                ]
                wrapped = [_wrap_fitz(c, cw - 6, 6.8) for c, (_, cw) in zip(cells, cols)]
                row_h = max(17, max(len(w) for w in wrapped) * 9.0 + 7)
                if y + row_h > height - 34:
                    y = new_page("Literature Discovery Table (continued)", sub)
                    y = draw_table_header(doc[-1], y)
                cur_pg = doc[-1]
                cur_pg.draw_rect(
                    fitz.Rect(margin, y, width - margin, y + row_h),
                    color=border, fill=(stripe if r_idx % 2 else (1, 1, 1)), width=0.5,
                )
                x = margin
                for ci, (lines, (_, cw)) in enumerate(zip(wrapped, cols)):
                    if (ci == 7 and r["pdf_url"].startswith("http")) or (ci == 8 and r["doi"].startswith("http")):
                        color = teal
                    elif ci == 1 and r["priority_tier"] == "High":
                        color = (0.05, 0.38, 0.22)
                    else:
                        color = (0.12, 0.14, 0.18)
                    for li, ln in enumerate(lines):
                        cur_pg.insert_text(fitz.Point(x + 3, y + 9.5 + li * 9.0), ln, fontsize=6.8, fontname="helv", color=color)
                    if ci == 7 and r["pdf_url"].startswith("http"):
                        cur_pg.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(x, y + 2, x + cw, y + row_h - 2), "uri": r["pdf_url"]})
                    elif ci == 8 and r["doi"].startswith("http"):
                        cur_pg.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(x, y + 2, x + cw, y + row_h - 2), "uri": r["doi"]})
                    x += cw
                y += row_h

            y = new_page("Detailed Paper Metadata & Indexed Abstracts", sub)
            max_card_w = width - 2 * margin - 16
            for r in rows:
                title_lines = _wrap_fitz(f"{r['index']}. {r['title']}", max_card_w, 9.8, "hebo")
                meta_lines = _wrap_fitz(
                    f"Priority: {r['priority_tier']} ({r['priority_score']}/22)  |  Authors: {r['authors']}  |  Year: {r['year']}  |  Source: {r['source']}  |  Type: {r['record_type']}",
                    max_card_w, 7.5,
                )
                abs_text = r["clean_abstract"] or "No indexed abstract was returned by the upstream scholarly index."
                abs_lines = _wrap_fitz(f"Indexed abstract (not full text): {abs_text}", max_card_w, 7.7)
                header_h = len(title_lines) * 11.5 + len(meta_lines) * 9.5 + 34
                if y + header_h + 22 > height - 34 and y > 90:
                    y = new_page("Detailed Paper Metadata & Indexed Abstracts (continued)", sub)
                cur_pg = doc[-1]
                cur_pg.draw_rect(fitz.Rect(margin, y, width - margin, y + 3), color=teal, fill=teal)
                cy = y + 14
                for ln in title_lines:
                    cur_pg.insert_text(fitz.Point(margin + 8, cy), ln, fontsize=9.8, fontname="hebo", color=navy)
                    cy += 11.5
                for ln in meta_lines:
                    cur_pg.insert_text(fitz.Point(margin + 8, cy), ln, fontsize=7.5, fontname="helv", color=muted)
                    cy += 9.5
                for lbl, uri in (("DOI", r["doi"]), ("Record", r["url"]), ("PDF", r["pdf_url"])):
                    txt = f"{lbl}: {uri}" if uri else f"{lbl}: Not provided"
                    clr = teal if uri and uri.startswith("http") else muted
                    shown = _wrap_fitz(txt, max_card_w, 7.4)[0]
                    cur_pg.insert_text(fitz.Point(margin + 8, cy), shown, fontsize=7.4, fontname="helv", color=clr)
                    if uri and uri.startswith("http"):
                        cur_pg.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(margin + 8, cy - 8, width - margin - 8, cy + 2), "uri": uri})
                    cy += 9.5
                cy += 3
                for ln in abs_lines:
                    if cy > height - 34:
                        cy = new_page(f"Paper {r['index']} Abstract (continued)", r["title"][:90])
                        cur_pg = doc[-1]
                    cur_pg.insert_text(fitz.Point(margin + 8, cy), ln, fontsize=7.7, fontname="helv", color=(0.14, 0.16, 0.20))
                    cy += 10.2
                y = cy + 12

        total = len(doc)
        for idx, cur_pg in enumerate(doc, start=1):
            cur_pg.draw_line(fitz.Point(margin, height - 26), fitz.Point(width - margin, height - 26), color=border, width=0.5)
            cur_pg.insert_text(
                fitz.Point(margin, height - 15),
                f"RAG-Based Academic Research Assistant  |  Literature Discovery Export  |  Page {idx}/{total}",
                fontsize=7, fontname="helv", color=muted,
            )
        return doc.tobytes()
    finally:
        doc.close()


def fast_analysis_pdf(topic, fast_data):
    """Export selected-paper Problem, Objectives, Methodology & Gaps report as PDF."""
    rows = (fast_data or {}).get("paper_rows", [])
    sgaps = (fast_data or {}).get("synthesized_gaps", [])
    doc = fitz.open()
    try:
        width, height, margin = 792, 612, 32
        navy, teal, muted = (0.10, 0.19, 0.31), (0.04, 0.45, 0.48), (0.35, 0.39, 0.43)
        border, stripe = (0.84, 0.87, 0.90), (0.96, 0.98, 0.99)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        sub = (
            f"Topic: {topic or 'Untitled'}  |  Selected: {len(rows)}  |  "
            f"Indexed abstracts: {fast_data.get('indexed_count', 0)}  |  "
            f"Missing: {fast_data.get('missing_count', 0)}  |  {stamp}"
        )

        def new_page(title, subtitle=""):
            pg = doc.new_page(width=width, height=height)
            pg.draw_rect(fitz.Rect(0, 0, width, 54), color=navy, fill=navy)
            pg.draw_rect(fitz.Rect(0, 54, width, 56.5), color=teal, fill=teal)
            pg.insert_text(fitz.Point(margin, 25), _pdf_safe(title)[:105], fontsize=13.0, fontname="hebo", color=(1, 1, 1))
            if subtitle:
                pg.insert_text(fitz.Point(margin, 43), _pdf_safe(subtitle)[:130], fontsize=7.8, fontname="helv", color=(0.86, 0.92, 0.96))
            return 70

        cols = [
            ("#", 18), ("Paper / Priority", 118), ("Problem", 114), ("Objectives", 112),
            ("Methodology", 122), ("Datasets & Metrics", 122), ("Limitations / Gaps", 122),
        ]

        def draw_header(pg, y0):
            x = margin
            pg.draw_rect(fitz.Rect(margin, y0, width - margin, y0 + 20), color=navy, fill=navy)
            for label, cw in cols:
                pg.insert_text(fitz.Point(x + 3, y0 + 13), label, fontsize=6.9, fontname="hebo", color=(1, 1, 1))
                x += cw
            return y0 + 20

        y = new_page("Selected-Paper Research Analysis (Abstract Extraction)", sub)
        doc[-1].insert_text(
            fitz.Point(margin, y),
            "Scope: Verbatim sentence extraction from cleaned indexed abstracts (preliminary screening). Verify final claims against full-text PDFs.",
            fontsize=7.2, fontname="helv", color=muted,
        )
        y = draw_header(doc[-1], y + 10)
        for r_idx, r in enumerate(rows):
            dm = f"Data: {r['Datasets']}\nMetrics: {r['Metrics / Findings']}"
            p_lbl = f"{r['title']} ({r['year']})\n[{r['priority_tier']} {r['priority_score']}/22 | {r['record_type']}]"
            cells = [str(r["index"]), p_lbl, r["Problem"], r["Objectives"], r["Methodology"], dm, r["Limitations / Gaps"]]
            wrapped = [_wrap_fitz(c, cw - 6, 6.2) for c, (_, cw) in zip(cells, cols)]
            # Keep individual cell readable without runaway page overflow
            wrapped = [w[:16] for w in wrapped]
            row_h = max(24, max(len(w) for w in wrapped) * 8.0 + 8)
            if y + row_h > height - 34:
                y = new_page("Selected-Paper Research Analysis (continued)", sub)
                y = draw_header(doc[-1], y)
            cur_pg = doc[-1]
            cur_pg.draw_rect(
                fitz.Rect(margin, y, width - margin, y + row_h),
                color=border, fill=(stripe if r_idx % 2 else (1, 1, 1)), width=0.5,
            )
            x = margin
            for ci, (lines, (_, cw)) in enumerate(zip(wrapped, cols)):
                for li, ln in enumerate(lines):
                    cur_pg.insert_text(fitz.Point(x + 3, y + 8.5 + li * 8.0), ln, fontsize=6.2, fontname="helv", color=(0.12, 0.14, 0.18))
                if ci == 1 and r["doi"].startswith("http"):
                    cur_pg.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(x, y + 2, x + cw, y + row_h - 2), "uri": r["doi"]})
                x += cw
            y += row_h

        # Page for Synthesized Gaps & References
        y = new_page("Synthesized Research Gaps & Opportunities", sub)
        max_w = width - 2 * margin - 12
        if sgaps:
            for g in sgaps:
                head_lines = _wrap_fitz(f"{g['theme']}  ({g['kind']} | {g['count']}/{g['total']} indexed papers)", max_w, 9.2, "hebo")
                body_lines = _wrap_fitz(f"{g['evidence']}  Sources: {g['citations']}", max_w, 7.6)
                blk_h = len(head_lines) * 11 + len(body_lines) * 9.8 + 14
                if y + blk_h > height - 34:
                    y = new_page("Synthesized Research Gaps (continued)", sub)
                cur_pg = doc[-1]
                cur_pg.draw_rect(fitz.Rect(margin, y, width - margin, y + blk_h - 4), color=border, fill=stripe, width=0.5)
                cy = y + 12
                for ln in head_lines:
                    cur_pg.insert_text(fitz.Point(margin + 6, cy), ln, fontsize=9.2, fontname="hebo", color=navy)
                    cy += 11
                for ln in body_lines:
                    cur_pg.insert_text(fitz.Point(margin + 6, cy), ln, fontsize=7.6, fontname="helv", color=(0.16, 0.18, 0.22))
                    cy += 9.8
                y += blk_h + 4
        else:
            doc[-1].insert_text(fitz.Point(margin + 4, y + 14), "No recurring gap theme matched >=2 indexed abstracts.", fontsize=8.5, fontname="helv", color=muted)
            y += 28

        exp_gaps = ((fast_data or {}).get("gaps") or {}).get("explicit_gaps", [])
        if exp_gaps:
            if y > height - 80:
                y = new_page("Explicit Gap Phrases in Abstracts", sub)
            doc[-1].insert_text(fitz.Point(margin, y + 8), "Explicit Author Gap Phrases", fontsize=10, fontname="hebo", color=teal)
            y += 20
            for eg in exp_gaps:
                for ln in _wrap_fitz(f"* {eg['quote']} {eg['citation']}", max_w, 7.4):
                    if y > height - 34:
                        y = new_page("Explicit Gap Phrases (continued)", sub)
                    doc[-1].insert_text(fitz.Point(margin + 4, y), ln, fontsize=7.4, fontname="helv", color=(0.14, 0.16, 0.20))
                    y += 9.5
                y += 3

        fut_dirs = ((fast_data or {}).get("gaps") or {}).get("future_directions", [])
        if fut_dirs:
            if y > height - 80:
                y = new_page("Author-Stated Future Directions", sub)
            doc[-1].insert_text(fitz.Point(margin, y + 8), "Author-Stated Future Directions", fontsize=10, fontname="hebo", color=teal)
            y += 20
            for fd in fut_dirs:
                for ln in _wrap_fitz(f"* {fd['quote']} {fd['citation']}", max_w, 7.4):
                    if y > height - 34:
                        y = new_page("Author-Stated Future Directions (continued)", sub)
                    doc[-1].insert_text(fitz.Point(margin + 4, y), ln, fontsize=7.4, fontname="helv", color=(0.14, 0.16, 0.20))
                    y += 9.5
                y += 3

        total = len(doc)
        for idx, cur_pg in enumerate(doc, start=1):
            cur_pg.draw_line(fitz.Point(margin, height - 26), fitz.Point(width - margin, height - 26), color=border, width=0.5)
            cur_pg.insert_text(
                fitz.Point(margin, height - 15),
                f"RAG-Based Academic Research Assistant  |  Selected-Paper Analysis  |  Page {idx}/{total}",
                fontsize=7, fontname="helv", color=muted,
            )
        return doc.tobytes()
    finally:
        doc.close()


def literature_table_pdf(topic, rows, gap_points=None, answer=""):
    """Multi-paper report PDF: proper landscape literature TABLE + gaps points + answer."""
    doc = fitz.open()
    try:
        width, height, margin = 792, 612, 32
        navy, teal, muted = (0.10, 0.19, 0.31), (0.04, 0.45, 0.48), (0.35, 0.39, 0.43)
        border, stripe = (0.80, 0.84, 0.88), (0.96, 0.98, 0.99)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        def new_page(title, subtitle=""):
            pg = doc.new_page(width=width, height=height)
            pg.draw_rect(fitz.Rect(0, 0, width, 54), color=navy, fill=navy)
            pg.draw_rect(fitz.Rect(0, 54, width, 56.5), color=teal, fill=teal)
            pg.insert_text(fitz.Point(margin, 25), _pdf_safe(title)[:105], fontsize=13.5, fontname="hebo", color=(1, 1, 1))
            if subtitle:
                pg.insert_text(fitz.Point(margin, 43), _pdf_safe(subtitle)[:130], fontsize=8, fontname="helv", color=(0.86, 0.92, 0.96))
            return 72

        cols = [("Authors", 92), ("Theme / Title", 150), ("Method", 150),
                ("Key Finding", 150), ("Limitation", 140)]
        # widen to fill page
        scale = (width - 2 * margin) / sum(w for _, w in cols)
        cols = [(label, w * scale) for label, w in cols]

        def draw_header(pg, y0):
            x = margin
            pg.draw_rect(fitz.Rect(margin, y0, width - margin, y0 + 20), color=navy, fill=navy)
            for label, cw in cols:
                pg.insert_text(fitz.Point(x + 3, y0 + 13), label, fontsize=7.4, fontname="hebo", color=(1, 1, 1))
                x += cw
            return y0 + 20

        sub = f"Topic: {topic or 'Untitled'}  |  Papers: {len(rows or [])}  |  {stamp}"
        y = new_page("Literature Comparison Table", sub)
        y = draw_header(doc[-1], y)
        for r_idx, r in enumerate(rows or []):
            cells = [str(r.get("Authors") or ""), str(r.get("Theme") or ""),
                     str(r.get("Method") or ""), str(r.get("Key Finding") or ""),
                     str(r.get("Limitation") or "")]
            wrapped = [_wrap_fitz(c, cw - 6, 7.0)[:18] for c, (_, cw) in zip(cells, cols)]
            row_h = max(22, max(len(w) for w in wrapped) * 9.2 + 8)
            if y + row_h > height - 36:
                y = new_page("Literature Comparison Table (continued)", sub)
                y = draw_header(doc[-1], y)
            pg = doc[-1]
            pg.draw_rect(fitz.Rect(margin, y, width - margin, y + row_h),
                         color=border, fill=(stripe if r_idx % 2 else (1, 1, 1)), width=0.6)
            x = margin
            for ci, (lines, (_, cw)) in enumerate(zip(wrapped, cols)):
                if ci:
                    pg.draw_line(fitz.Point(x, y), fitz.Point(x, y + row_h), color=border, width=0.6)
                for li, ln in enumerate(lines):
                    pg.insert_text(fitz.Point(x + 3, y + 10 + li * 9.2), ln, fontsize=7.0,
                                   fontname="helv", color=(0.12, 0.14, 0.18))
                x += cw
            y += row_h

        # Gaps in points + answer
        y = new_page("Research Gaps (points) & Answer", sub)
        max_w = width - 2 * margin - 10
        doc[-1].insert_text(fitz.Point(margin, y), "Research Gaps", fontsize=13, fontname="hebo", color=teal)
        y += 20
        pts = [str(g).strip() for g in (gap_points or []) if str(g).strip()] or ["No explicit gap identified in the selected papers."]
        for i, g in enumerate(pts, 1):
            for li, ln in enumerate(_wrap_fitz(g, max_w - 18, 8.6)):
                if y > height - 40:
                    y = new_page("Research Gaps (continued)", sub)
                prefix = f"{i}. " if li == 0 else "    "
                doc[-1].insert_text(fitz.Point(margin + 4, y), _pdf_safe(prefix + ln), fontsize=8.6,
                                    fontname="helv", color=(0.14, 0.16, 0.20))
                y += 11.5
            y += 5
        if answer:
            y += 8
            if y > height - 70:
                y = new_page("Answer from these papers", sub)
            doc[-1].insert_text(fitz.Point(margin, y), "Answer from these papers", fontsize=13, fontname="hebo", color=teal)
            y += 20
            for ln in _wrap_fitz(str(answer), max_w, 8.6):
                if y > height - 40:
                    y = new_page("Answer (continued)", sub)
                doc[-1].insert_text(fitz.Point(margin + 4, y), ln, fontsize=8.6,
                                    fontname="helv", color=(0.14, 0.16, 0.20))
                y += 11.5
        total = len(doc)
        for idx, pg in enumerate(doc, start=1):
            pg.insert_text(fitz.Point(margin, height - 16),
                           f"RAG-Based Academic Research Assistant  |  Multi-paper Report  |  Page {idx}/{total}",
                           fontsize=7, fontname="helv", color=muted)
        return doc.tobytes()
    finally:
        doc.close()
