import pymupdf as fitz


def extract_text_from_pdf(pdf_path):
    """
    Extract text from every page of an academic research paper.
    Page numbers are preserved for future citation support.
    """
    document = fitz.open(pdf_path)

    try:
        return _extract_pages(document)
    finally:
        document.close()


def extract_text_from_pdf_bytes(pdf_bytes):
    """Extract page text from PDF bytes without persisting the source file."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("The supplied content is not a PDF file.")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return _extract_pages(document)
    finally:
        document.close()


def extract_pdf_metadata_from_bytes(pdf_bytes):
    """Read embedded document properties without treating them as verified bibliography."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("The supplied content is not a PDF file.")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return dict(document.metadata or {})
    finally:
        document.close()


def _extract_pages(document):

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        pages.append({
            "page_number": page_number,
            "text": text
        })

    return pages


