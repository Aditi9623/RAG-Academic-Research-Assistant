from pathlib import Path

from pdf_processor import extract_text_from_pdf
from text_cleaner import clean_text


def test_pdf_extraction_and_cleaning():
    project_root = Path(__file__).resolve().parent.parent
    pdf_path = project_root / "dataset" / "papers" / "paper_001.pdf"

    assert pdf_path.exists(), f"PDF not found: {pdf_path}"

    pages = extract_text_from_pdf(str(pdf_path))

    assert len(pages) > 0, "PDF should contain at least one page"

    first_page = pages[0]
    assert first_page["page_number"] == 1
    assert isinstance(first_page["text"], str)

    cleaned_text = clean_text(first_page["text"])
    assert isinstance(cleaned_text, str)
