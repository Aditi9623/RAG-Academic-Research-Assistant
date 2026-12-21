# RAG Academic Research Assistant

A Streamlit research workbench for scholarly discovery, evidence-grounded question answering, paper comparison, research-gap screening, and evidence-based drafting.

## Features

- Search scholarly records from OpenAlex and Crossref and combine duplicate records.
- Display paper metadata and indexed abstracts; retrieve accessible PDFs when a source provides a usable link.
- Extract PDF text, label abstract-only evidence, and report unavailable or mismatched sources rather than attributing unsupported content.
- Chunk source text, generate embeddings, retrieve passages with FAISS, and rerank candidates with a Cross-Encoder.
- Generate answers with the configured local Qwen model when available, with a cited extractive fallback if generation fails.
- Compare selected papers using cited source passages, identify candidate gaps and future directions for researcher review, and draft a structured outline/report.
- Review uploaded papers in memory and export Markdown, PDF, and CSV reports.
- Run BM25, FAISS semantic retrieval, and FAISS plus Cross-Encoder baselines against the same manually verified evaluation cases.

## Technology stack

Python 3.12, Streamlit, OpenAlex API, Crossref API, PyMuPDF, NumPy, Sentence Transformers, FAISS, PyTorch, Transformers, and pytest.

## Installation

Use Python 3.12 (tested with Python 3.12.10). From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the Python launcher is unavailable, create `.venv` with the installed Python 3.12 executable, then use `.venv\Scripts\python.exe` for the remaining commands. Do not commit `.venv`, credentials, or downloaded model weights.

## Run the app

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL shown by Streamlit. In **Multi-paper research**, enter a topic, search, select records, and run analysis. The report distinguishes indexed-abstract evidence from extractable full-text evidence. OpenAlex/Crossref searches use their public APIs. `OPENALEX_MAILTO` is optional. Model weights are fetched from Hugging Face on first use, so model initialization may require network access, several gigabytes of storage, and additional time.

## Run tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Evaluation status

Updated **2026-12-20**: active corpus rebuilt and verified at **10 papers / 616 chunks** (`dataset/processed/source_mapping_audit.csv`). Latest automated suite (`reports/final_pytest_2026-12-20.txt`): `See reports/final_pytest_2026-12-20.txt`. Exploratory 4-system ablation (`evaluation_results/four_system_ablation_v2_20261219T063104991043Z.csv`) ran on `V001-V003` (single judged positive `P003` per query; conventional P@5 and nDCG@5 remain unavailable pending human review of `24` rows in `evaluation_results/manual_judgment_pool_v2.csv`). Live 10-query check (`reports/e2e_10query_check_2026-12-19.md`): Qwen-routed queries attempted: 4 | Accepted by exact-source guard: 0 | Extractive fallback used: 4.

Legacy standalone scripts (`src/reranker.py`, `src/retrieval.py`, `src/evidence_selector.py`, `src/embedding_generator.py`, `src/faiss_index.py`) retain cwd-relative paths and import-time loading; use `app.py`, `src/rag_pipeline.py`, and `evaluation/run_ablation_v2.py` as the supported entry points. Note: `.venv` may print a pip warning for unused `pymupdf4llm 2.1` / `pymupdf_layout 2.1` conflicting with pinned `pymupdf 1.28.2`.

## Limitations

PDF access depends on source permissions and availability. Scanned documents are not OCR-processed. Paper comparison and gap detection use phrase/keyword rules and require researcher review. Citation resolution and lexical support checks do not verify semantic entailment. DOI metadata checks are available in the app but do not prove that a downloaded PDF is the version of record. Unsupported report sections are left unreported rather than fabricated.

Uploaded and newly discovered papers are processed in memory; they are not silently added to the project corpus. Keep original and verified datasets separate when preparing research results.
