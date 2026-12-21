"""In-memory uploaded PDF processing; templates are never scientific evidence."""

import re

from .chunker import create_chunks
from .pdf_processor import extract_pdf_metadata_from_bytes, extract_text_from_pdf_bytes
from .research_workflow import _metadata, _title_match
from .text_cleaner import clean_text


ROLES = (
    "Research paper",
    "Conference template",
    "Dissertation template",
    "Project-report template",
    "Guidelines",
    "Reference document",
)
TEMPLATE_ROLES = frozenset(ROLES[1:5])
MAX_UPLOAD_BYTES = 40 * 1024 * 1024


def infer_role(filename, text=""):
    sample = re.sub(r"[_-]+", " ", f"{filename} {text[:2500]}".casefold())
    if re.search(r"conference", sample) and re.search(r"template|format|guideline", sample):
        return "Conference template"
    if re.search(r"dissertation|thesis", sample) and re.search(r"template|format|guideline", sample):
        return "Dissertation template"
    if re.search(r"project report", sample) and re.search(r"template|format|guideline", sample):
        return "Project-report template"
    if re.search(r"dissertation|thesis", sample):
        return "Dissertation template"
    if re.search(r"project report", sample):
        return "Project-report template"
    if re.search(r"guideline|instruction", sample):
        return "Guidelines"
    if re.search(r"template|format", sample):
        return "Conference template"
    if re.search(r"abstract|introduction|methodology|references|doi", sample):
        return "Research paper"
    return "Reference document"


def extract_template_headings(pages):
    """Find likely numbered/standalone headings while preserving their order."""
    headings, seen = [], set()
    pattern = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?[A-Z][A-Za-z0-9 ,:&()/'-]{2,90}$")
    for page in pages:
        for raw in str(page.get("text", "")).splitlines():
            line = re.sub(r"\s+", " ", raw).strip(" \t.:;")
            key = line.casefold()
            if len(line) < 3 or len(line) > 90 or key in seen:
                continue
            if pattern.match(line) and (line.isupper() or re.match(r"^(\d+(\.\d+)*[.)]?\s+|Abstract\b|Keywords\b|References\b|Appendix\b|Conclusion\b|Introduction\b|Methodology\b)", line, re.I)):
                headings.append(line)
                seen.add(key)
    return headings


def process_uploaded_pdfs(files, roles):
    """Extract uploaded documents in memory and return chunks/statuses/headings."""
    chunks, documents, errors = [], [], []
    for index, uploaded in enumerate(files, start=1):
        name = getattr(uploaded, "name", f"upload-{index}.pdf")
        upload_key = f"{index}:{name}"
        role = roles.get(upload_key, roles.get(name, infer_role(name)))
        paper_id = f"UPLOAD-{index:02d}"
        entry = {"paper_id": paper_id, "openalex_id": paper_id, "upload_key": upload_key, "title": name, "authors": "", "year": "", "doi": "", "url": "", "paper_url": "", "role": role, "content_status": "unreadable"}
        try:
            content = uploaded.getvalue()
            if len(content) > MAX_UPLOAD_BYTES:
                raise ValueError(f"PDF exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB per-file processing limit.")
            pages = extract_text_from_pdf_bytes(content)
            pdf_metadata = extract_pdf_metadata_from_bytes(content)
        except Exception as error:
            entry["error"] = str(error)
            documents.append(entry)
            errors.append(f"{name}: {error}")
            continue
        all_text = "\n".join(page["text"] for page in pages)
        embedded_title = clean_text(pdf_metadata.get("title", ""))
        embedded_author = clean_text(pdf_metadata.get("author", ""))
        entry["pdf_metadata_title"] = embedded_title
        entry["authors"] = embedded_author
        entry["metadata_source"] = "embedded PDF properties (unverified)"
        doi_match = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", all_text, re.IGNORECASE)
        if doi_match:
            doi = doi_match.group(1).rstrip(".,;:)")
            entry["doi"] = doi
            entry["url"] = f"https://doi.org/{doi}"
            entry["paper_url"] = entry["url"]
        if not clean_text(all_text):
            entry["content_status"] = "no extractable text (possibly scanned; OCR unavailable)"
            entry["template_headings"] = []
            documents.append(entry)
            errors.append(f"{name}: no extractable text; scanned image PDFs need OCR, which is not configured.")
            continue
        entry["content_status"] = "text extracted"
        entry["page_count"] = len(pages)
        entry["template_headings"] = extract_template_headings(pages) if role in TEMPLATE_ROLES else []
        check = _title_match(name.rsplit(".", 1)[0], pages[0]["text"])
        for page in pages:
            text = clean_text(page.get("text", ""))
            for part, chunk in enumerate(create_chunks(text, 500, 100), start=1):
                chunks.append(_metadata(entry, paper_id, page["page_number"], f"{paper_id}_P{page['page_number']}_C{part}", chunk, "uploaded_pdf", check))
                chunks[-1]["role"] = role
        documents.append(entry)
    return {"documents": documents, "chunks": chunks, "errors": errors}


def draft_with_template(topic, evidence, headings):
    """Keep template headings/order and fill only with direct source excerpts."""
    from .paper_drafter import build_paper_draft
    from .research_workflow import _sentences

    base = build_paper_draft(topic, evidence)

    def compact_section(items, max_items=3, max_chars=320):
        compacted = []
        seen = set()

        for item in items or []:
            raw = str(item).strip()
            citation_match = re.search(r"(\[Source:.*\])\s*$", raw)

            if citation_match:
                citation = citation_match.group(1)
                body = raw[:citation_match.start()].strip()
            else:
                citation = ""
                body = raw

            body = re.sub(r"^(?:[-*>]\s*)+", "", body).strip()
            body = body.strip('"').strip()
            sentences = _sentences(body)
            excerpt = sentences[0].strip() if sentences else body

            if len(excerpt) > max_chars:
                excerpt = excerpt[:max_chars - 3].rsplit(" ", 1)[0] + "..."

            if not excerpt:
                continue

            signature = excerpt.casefold()
            if signature in seen:
                continue
            seen.add(signature)

            if citation:
                compacted.append(f'- "{excerpt}" {citation}')
            else:
                compacted.append(f'- "{excerpt}"')

            if len(compacted) >= max_items:
                break

        return compacted

    ordered = []
    aliases = (
        (("introduction", "background", "objective", "problem statement"), "Introduction"),
        (("literature", "related work", "prior work"), "Literature review"),
        (("research gap", "gap"), "Author-stated research gaps"),
        (("limitation", "challenge"), "Author-stated challenges"),
        (("future", "opportunity"), "Author-stated future directions"),
        (("method", "approach", "design"), "Proposed methodology"),
        (("conclusion", "summary"), "Conclusion"),
    )
    stop_words = {"section", "chapter", "paper", "report", "and", "the", "of", "for", "on", "to"}
    for heading in headings or []:
        if heading.casefold() in {"references", "reference"}:
            continue
        key = next((name for name in base["sections"] if name.casefold() == heading.casefold()), None)
        content = base["sections"].get(key, []) if key else []
        if not key:
            normalized = heading.casefold()
            mapped = next((section for terms, section in aliases if any(term in normalized for term in terms)), None)
            if mapped:
                content = base["sections"].get(mapped, [])
            elif not any(term in normalized for term in ("abstract", "keyword")):
                terms = {term for term in re.findall(r"[a-z]{4,}", normalized) if term not in stop_words and not term.isdigit()}
                for item in evidence or []:
                    for sentence in _sentences(str(item.get("text", ""))):
                        if terms and not terms.intersection(re.findall(r"[a-z]{4,}", sentence.casefold())):
                            continue
                        page = item.get("page", item.get("page_number", "Unknown"))
                        citation = f"[Source: {item.get('title') or 'Untitled'}; Paper ID: {item.get('paper_id') or 'Unknown'}; Page: {page}]"
                        content.append(f'> "{sentence}" {citation}')
                        break
                    if content:
                        break
        content = compact_section(content, max_items=3, max_chars=320)
        ordered.append((heading, content))
    if not ordered:
        ordered = list(base["sections"].items())
    missing = [heading for heading, items in ordered if not items]
    base.update({"sections": dict(ordered), "missing_sections": missing, "template_applied": bool(headings), "draft_status": "Template-guided, evidence-excerpt draft; unsupported headings remain marked for completion." if headings else "Evidence-based draft; no template headings detected."})
    return base
