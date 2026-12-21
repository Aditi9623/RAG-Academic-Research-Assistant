"""Expand pending questions into a query-by-source manual annotation worksheet."""

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "questions_pending.csv"
PAPERS_PATH = PROJECT_ROOT / "dataset" / "processed" / "papers_metadata.csv"
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "annotation_worksheet.csv"

FIELDS = (
    "question_id",
    "topic_stratum",
    "research_question",
    "question_review_status",
    "source_paper_id",
    "paper_title",
    "authors",
    "year",
    "doi",
    "paper_url",
    "pdf_file",
    "relevance_judgment",
    "relevance_grade_0_to_3",
    "evidence_chunk_ids",
    "evidence_quote_and_page",
    "citation_verification_status",
    "reviewer",
    "review_date",
    "review_notes",
)


def prepare_annotation_worksheet():
    with QUESTIONS_PATH.open(encoding="utf-8-sig", newline="") as stream:
        questions = list(csv.DictReader(stream))
    with PAPERS_PATH.open(encoding="utf-8-sig", newline="") as stream:
        papers = list(csv.DictReader(stream))

    if not questions or not papers:
        raise ValueError("Question bank or source-paper catalog is empty.")

    rows = []
    for question in questions:
        for paper in papers:
            paper_number = int(float(paper["paper_number"]))
            rows.append({
                "question_id": question["question_id"],
                "topic_stratum": question["topic_stratum"],
                "research_question": question["research_question"],
                "question_review_status": question["question_review_status"],
                "source_paper_id": f"P{paper_number:03d}",
                "paper_title": paper.get("title", ""),
                "authors": paper.get("authors", ""),
                "year": paper.get("year", ""),
                "doi": paper.get("doi", ""),
                "paper_url": paper.get("paper_url", ""),
                "pdf_file": paper.get("pdf_file", ""),
                "relevance_judgment": "PENDING",
                "relevance_grade_0_to_3": "PENDING",
                "evidence_chunk_ids": "PENDING",
                "evidence_quote_and_page": "PENDING",
                "citation_verification_status": "PENDING",
                "reviewer": "",
                "review_date": "",
                "review_notes": "",
            })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return OUTPUT_PATH, len(questions), len(papers), len(rows)


if __name__ == "__main__":
    path, question_count, paper_count, row_count = prepare_annotation_worksheet()
    print(f"Questions: {question_count}; source papers: {paper_count}; pending annotations: {row_count}")
    print(f"Worksheet: {path}")
