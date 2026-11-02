from io import BytesIO

import fitz

from src.pdf_reports import comparison_report_pdf, draft_report_pdf
from src.uploaded_documents import TEMPLATE_ROLES, draft_with_template, extract_template_headings, infer_role, process_uploaded_pdfs


class Upload(BytesIO):
    def __init__(self, name, content):
        super().__init__(content)
        self.name = name

    def getvalue(self):
        return super().getvalue()


def make_pdf(text):
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 740), text, fontsize=12)
    data = document.tobytes()
    document.close()
    return data


def test_uploaded_pdf_chunks_keep_page_and_role_separation():
    paper = Upload("study.pdf", make_pdf("Research study. Our objective is to evaluate retrieval. A limitation is noisy evidence."))
    template = Upload("conference_template.pdf", make_pdf("1 Introduction\n2 Methodology\n3 Results\nReferences"))
    result = process_uploaded_pdfs(
        [paper, template],
        {"study.pdf": "Research paper", "conference_template.pdf": "Conference template"},
    )

    assert len(result["documents"]) == 2
    assert all(chunk["page"] == "1" for chunk in result["chunks"])
    assert {chunk["role"] for chunk in result["chunks"]} == {"Research paper", "Conference template"}
    headings = result["documents"][1]["template_headings"]
    assert headings[:3] == ["1 Introduction", "2 Methodology", "3 Results"]


def test_scanned_or_empty_pdf_is_reported_without_claiming_ocr():
    document = fitz.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    result = process_uploaded_pdfs([Upload("scan.pdf", data)], {"scan.pdf": "Research paper"})

    assert "OCR unavailable" in result["documents"][0]["content_status"]
    assert result["errors"]
    assert not result["chunks"]


def test_upload_uses_only_embedded_metadata_and_literal_doi_as_unverified():
    document = fitz.open()
    page = document.new_page()
    page.insert_text((50, 80), "Research paper. DOI: 10.1234/example.article.")
    document.set_metadata({"title": "Embedded title", "author": "A. Paper Author"})
    content = document.tobytes()
    document.close()
    result = process_uploaded_pdfs([Upload("uploaded.pdf", content)], {"uploaded.pdf": "Research paper"})
    paper = result["documents"][0]

    assert paper["title"] == "uploaded.pdf"
    assert paper["pdf_metadata_title"] == "Embedded title"
    assert paper["authors"] == "A. Paper Author"
    assert paper["doi"] == "10.1234/example.article"
    assert paper["url"] == "https://doi.org/10.1234/example.article"
    assert paper["metadata_source"] == "embedded PDF properties (unverified)"


def test_template_draft_preserves_order_and_leaves_unsupported_sections_empty():
    draft = draft_with_template("Topic", [], ["1 Introduction", "2 Methodology", "References"])

    assert list(draft["sections"]) == ["1 Introduction", "2 Methodology"]
    assert draft["missing_sections"] == ["1 Introduction", "2 Methodology"]
    assert draft["template_applied"]


def test_template_heading_is_filled_only_with_matching_source_evidence():
    evidence = [{"title": "Paper", "paper_id": "P1", "page": "3", "text": "Our methodology evaluates retrieval using a public dataset."}]
    draft = draft_with_template("Topic", evidence, ["2 Methodology", "3 Results"])

    assert draft["sections"]["2 Methodology"]
    assert "Our methodology evaluates retrieval" in draft["sections"]["2 Methodology"][0]
    assert draft["sections"]["3 Results"] == []


def test_dissertation_and_project_report_templates_have_distinct_roles():
    assert infer_role("conference_template.pdf") == "Conference template"
    assert infer_role("dissertation_format.pdf") == "Dissertation template"
    assert infer_role("project_report_template.pdf") == "Project-report template"
    assert infer_role("project-report-template.pdf") == "Project-report template"
    assert {
        infer_role("conference_template.pdf"),
        infer_role("dissertation_format.pdf"),
        infer_role("project_report_template.pdf"),
    } <= TEMPLATE_ROLES


def test_comparison_pdf_contains_metadata_evidence_and_is_parseable():
    paper = {"title": "Test paper", "authors": "A. Author", "year": 2025, "doi": "10.1000/test", "url": "https://doi.org/10.1000/test", "content_status": "full_text_pdf"}
    comparison = [{"paper_id": "P1", "title": "Test paper", "content_type": "full_text_pdf", "Objectives": [{"quote": "Our objective studies retrieval.", "citation": "[P1, p. 2]"}], "Methodology": [], "Models": [], "Datasets": [], "Evaluation metrics": [], "Findings": [], "Limitations": []}]
    output = comparison_report_pdf("retrieval", [paper], comparison, {"explicit_gaps": [], "inferred_opportunities": []})
    document = fitz.open(stream=output, filetype="pdf")
    text = "\n".join(page.get_text() for page in document)

    assert len(document) >= 3
    assert "Academic Paper Comparison" in text
    assert "10.1000/test" in text
    assert "Our objective studies retrieval." in text
    assert "[P1, p. 2]" in text
    assert document[0].get_links()


def test_single_paper_pdf_is_labeled_as_analysis_not_comparison():
    paper = {"title": "One paper", "authors": "A. Author", "year": 2025}
    row = {"paper_id": "P1", "title": "One paper", "content_type": "full_text_pdf", **{field: [] for field in ("Objectives", "Methodology", "Models", "Datasets", "Evaluation metrics", "Findings", "Limitations")}}
    data = comparison_report_pdf("topic", [paper], [row], {"explicit_gaps": [], "inferred_opportunities": []}, report_title="Structured Single-Paper Analysis")
    document = fitz.open(stream=data, filetype="pdf")

    assert "Structured Single-Paper Analysis" in document[0].get_text()
    assert "Analyzed source" in document[0].get_text()


def test_draft_pdf_contains_sections_and_references():
    output = draft_report_pdf({"title": "Topic", "draft_status": "Evidence-based", "sections": {"Introduction": ["A supported quote [P1, p. 1]"]}, "references": ["A. Author (2025). Test paper."]})
    document = fitz.open(stream=output, filetype="pdf")
    text = "\n".join(page.get_text() for page in document)
    assert "Introduction" in text
    assert "A supported quote" in text
    assert "Test paper" in text
