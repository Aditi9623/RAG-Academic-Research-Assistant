# Project Audit

Audit date: 2026-11-09

## Repository scope

The repository contains a Streamlit application, 20+ focused source modules, 12 test modules, local and verified PDF corpora, processed CSV/NumPy/FAISS artifacts, and prior retrieval evaluation CSVs. `git status` was clean at the start of this audit. No `AGENTS.md` was found. The Git index tracks the processed corpus artifacts used by the default application (`chunks.csv`, `faiss_index.index`, and metadata), so the current Q&A startup is not dependent on an ignored local-only index.

## Baseline execution

The requested pre-change command was attempted:

```powershell
$env:HF_HUB_OFFLINE='1'
.\venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

The first attempt in this agent shell failed because bare `python` was not on PATH. The specified `.venv` interpreter initially reported its base interpreter missing, but after execution permission was granted, the exact interpreter ran as Python 3.12.10. Installing the existing `requirements.txt` into `.venv` resolved collection errors (missing pandas/Streamlit and Torch DLL load failure). The actual full-suite result is **93 passed, 0 failed, 0 skipped** in 286.55 seconds. Import verification passed for the declared core packages. Pip reported that pre-existing `pymupdf4llm` and `pymupdf-layout` packages require PyMuPDF 2.1, which conflicts with the project's pinned PyMuPDF 1.28.2; neither is imported by project source.

## Current module assessment

| Area | Status from source inspection | Main evidence / limitation |
|---|---|---|
| Streamlit interface | Implemented | `app.py` exposes Research Q&A, OpenAlex/Crossref discovery, gap/outline synthesis, multi-paper research, and uploaded PDF workflows. Discovery now searches both indexes and surfaces partial failures; focused tests pass. Baseline suite passed; live model/API behavior remains unverified. |
| Scholarly discovery | Implemented | `src/academic_search.py` searches OpenAlex and Crossref, reconstructs abstracts, merges duplicates, ranks records, and preserves partial-source errors. The live APIs were not exercised. |
| Discovery full-text workflow | Implemented with access limits | `src/research_workflow.py` searches/downloads accessible PDFs in memory and records abstract-only/unavailable cases. Provider availability and network behavior are not verified here. |
| PDF extraction | Implemented | `src/pdf_processor.py` uses PyMuPDF, retains page numbers, exposes byte-based extraction and metadata, and reports no-text documents in upload flow. OCR is explicitly unavailable. |
| Chunking / cleaning | Implemented | `src/chunker.py` and `src/text_cleaner.py`; tests exist. Full corpus rebuild was not run. |
| Embeddings / FAISS | Implemented in competing paths | `src/embedding_generator.py`, `src/embedding_generator_verified.py`, and `src/faiss_index.py`; tracked normal and verified artifacts exist. `src/faiss_index.py` has cwd-relative paths and import-time indexing side effects, making it fragile as a reusable module. |
| Main retrieval / reranking | Implemented | `src/rag_pipeline.py` loads FAISS, chunks, SentenceTransformer and CrossEncoder, checks index-row alignment, retrieves/reranks, filters evidence, and maps metadata. Models initialize at module import; this can make startup expensive and model-download failures are runtime risks. |
| Answer generation | Implemented with grounded fallbacks | `src/llm_generator.py` uses Qwen for selected categories and extractive/template routes for definitions, gaps, limitations, and evaluation. The model path is not verified here; broad generation fallback can mask model errors from end users though it surfaces a fallback label. |
| Research gap / comparison / drafting | Implemented, heuristic | `src/paper_drafter.py` and workflow functions attach evidence, separate explicit phrases from inferred opportunities, and leave unsupported sections empty. Phrase matching is not semantic validation and requires researcher review. |
| Evaluation metrics | Partially implemented | `src/evaluation_metrics.py` and `evaluate_rag.py` currently contain 3 queries, each with one known positive (`P003`). Earlier CSV output used `precision_at_k` for judged-only precision; the implementation has now been corrected so conventional P@k is unavailable when any top-k result is unjudged and judged-only precision is a separate field. A 50-question reviewed dataset, BM25 baseline, semantic-only vs reranked comparison, human answer-quality annotation, and graphs remain incomplete. Existing data cannot support comparative performance claims. |
| Tests | Passed | Latest run after the evaluation metric correction: 95 passed, 0 failed, 0 skipped. Tests cover chunking, cleaning, PDF processing, upload workflow, Streamlit flows, question categories, evidence answer and metric logic. Live API behavior and deployed cloud operation are not established by this suite. |
| Deployment | Partly prepared | Relative app paths, `.streamlit/config.toml`, tracked corpus/index and pinned `requirements.txt` are present. No deployment manifest or verified cloud deployment exists. Model weights require network/cache and could exceed cloud startup/memory budgets. Secrets are not needed for current public discovery APIs; optional OpenAlex mailto is environment-configured. |

## Critical issues

1. **Bare `python` is unavailable in this agent shell:** invoke `.venv\Scripts\python.exe` directly. That interpreter now works and the baseline test suite passed.
2. **Evaluation claims are not yet dissertation-grade:** only three sparse-positive queries are encoded in `evaluate_rag.py`; the checked-in historical CSVs include unjudged/empty relevant IDs. They cannot establish accuracy or a reliable comparison between BM25, FAISS, and reranking.
3. **Cloud runtime is unverified:** Qwen, embedding, and CrossEncoder models are loaded locally and may require large downloads/memory. No live deployment or startup check has been performed.
4. **Legacy script path fragility:** the standalone `src/faiss_index.py`, `src/retrieval.py`, and `src/reranker.py` use working-directory-relative data paths and perform heavy work at import time. The primary app path uses `rag_pipeline.py`, which resolves project paths relative to its file.
5. **No OCR:** image-only PDFs are properly reported as unreadable, but scanned-paper analysis needs OCR support to be complete.

## Dependency audit

`requirements.txt` declares direct app/runtime packages: Streamlit 1.64.0, pandas 3.0.5, requests 2.34.2, PyMuPDF 1.28.2, NumPy 2.5.3, faiss-cpu 1.15.1, sentence-transformers 6.1.0, torch 2.14.0, transformers 5.17.0, and pytest 9.1.1. Source imports align with declared direct dependencies (`pymupdf` is imported as `pymupdf`/`fitz`; FAISS as `faiss`). These pins installed successfully in Python 3.12.10 and passed core import verification. An environment-only conflict remains from pre-existing optional `pymupdf4llm`/`pymupdf-layout` packages, neither imported by the repository; requirements were left unchanged.

## Exact three-day task breakdown

### Day 1 — restore and verify core runtime

- Restore a working Python 3.12 interpreter/environment and install the pinned requirements; capture actual install/import failures before changing pins.
- Run the full test suite; fix highest-impact app/import/PDF/index failures in small changes.
- Verify OpenAlex/Crossref with mocked tests and a separately labeled live check when network is available.
- Verify reproducible corpus/index rebuild and row-to-source mapping; make legacy index/retrieval scripts project-root-relative and safe to import if they remain supported.
- Check local model loading, model download behavior, Qwen answer fallback and resource usage.

### Day 2 — research workflow and valid evaluation

- Exercise topic discovery through abstract/full-text analysis; document unavailable full text faithfully.
- Review multi-paper comparison, source attribution, gap synthesis and outline output against real source passages.
- Create the approximately 50-question, five-topic dataset with paper/evidence relevance judgments and expected points manually checked against the cited source PDFs.
- Implement shared-query BM25, FAISS, and FAISS+CrossEncoder comparisons; report P@5, Recall@5, MRR, nDCG@5 only for judged labels and keep unjudged distinct.
- Run experiments and produce raw CSV, summary tables, and plots; record answer quality only with human ratings, not inferred scores.

### Day 3 — demonstration and dissertation package

- Run automated and workflow-level tests; report exact test counts and remaining failures.
- Test startup from a clean environment and review Streamlit Cloud memory/model/corpus constraints; deploy only if credentials/account access are available and verify the live URL.
- Prepare factual architecture, methodology, experimental setup, results, limitations, and future work docs strictly from implemented behavior and measured outputs.
- Finalize demo checklist, reproducible commands, CSVs/plots, and progress log; mark unavailable tasks plainly.

## Files likely to change

- `PROJECT_AUDIT.md` — this audit and sequencing.
- `PROJECT_PROGRESS.md` — dated execution status, blocker, and next action.
- `requirements.txt` — only after installation/resolution evidence identifies a real dependency issue.
- `src/academic_search.py`, `src/research_workflow.py`, `src/pdf_processor.py`, `src/rag_pipeline.py`, `src/llm_generator.py`, `src/paper_drafter.py`, `app.py` — targeted fixes only if baseline execution or source-grounded checks expose defects.
- `src/faiss_index.py`, `src/retrieval.py`, `src/reranker.py` — remove cwd dependence and import side effects if retaining these as supported standalone tools.
- `evaluate_rag.py`, `src/evaluation_metrics.py`, new evaluation dataset/scripts under `evaluation/` — expand only with reviewed judgments and actual experiments.
- `src/test_*.py` — add regression tests alongside verified fixes.
- `README.md`, deployment configuration, and dissertation documentation — update after runtime/evaluation facts are established.

## First priority completed

Installed the existing pinned dependencies into the specified `.venv` with Python 3.12.10, verified core imports, and ran the full baseline suite successfully (93 passed, 0 failed, 0 skipped). Next priorities are source-level review of topic-to-evidence behavior and a manually reviewed evaluation set with fair BM25/FAISS/reranking comparisons.

## Follow-up end-to-end audit (2026-11-09)

The multi-paper workbench now supports a report download covering the selected-paper overview, abstract/full-text evidence levels, paper-wise comparisons, author-stated gaps/future directions, review-labeled candidate questions, outline, and DOI references. A mocked integration test supplies OpenAlex and Crossref responses plus a generated sample PDF and checks the topic workflow through report generation. It mocks embedding/reranking/generation and does not validate the live Qwen model or real external services. Gap identification and paper comparison remain transparent phrase-matching heuristics; source-context and semantic support require researcher review. Scanned PDFs remain unsupported without OCR.

The evaluation worksheet contains 20 draft questions paired against 15 corpus papers (300 pending annotations, no auto-assigned labels). Three source-backed positive-only queries were run against BM25, FAISS semantic retrieval, and FAISS plus CrossEncoder on the same 586 chunks. This produced nine raw result rows in `evaluation_results/three_system_comparison_20261109T164626254010Z.csv`. The sample is too small and incompletely judged for comparative claims; conventional P@5 is correctly unavailable where labels are incomplete.

The latest full suite completed with CPU thread counts limited: **99 collected, 99 passed, 0 failed, 0 skipped** (326.15s). An unconstrained attempt exited with a native Torch access violation in the existing long-context CrossEncoder test; that individual test passed when run with the same CPU thread limits. Treat the constrained run as the verified suite result and investigate runtime stability separately if unconstrained execution is required.

## Citation-mapping correction and Q006–Q010 review (2026-11-10)

Official PLOS and ACL metadata were checked. The PLOS DOI `10.1371/journal.pdig.0000877` is the 2025 review in *PLOS Digital Health* 4(6), e0000877, published June 11, 2025. The local files `paper_001.pdf` and `paper_002.pdf` both contain *A RAG-Based Institutional Assistant*, not either cataloged Springer/PLOS paper. The official arXiv record for that content is arXiv:2501.13880. The P002 file is now correctly mapped to P016; its duplicate is quarantined, P001/P002 incorrect chunks are removed from the active corpus, and PLOS has no local PDF/chunk association. The main chunk, embedding, and IndexFlatL2 artifacts are aligned at 569 rows. P011 title/authors are corrected from the official ACL Anthology page, while the prior PDF display-title difference is documented. `dataset/processed/source_mapping_audit.csv` records original and corrected identities and hashes.

Four focused source-mapping tests pass; the mocked topic-to-report Streamlit test passed on rerun (one earlier attempt failed). The Q006–Q010 review batch has 17 suggestions, all pending human review. The previous nine-row system comparison is pre-correction and must be treated as superseded; no comparison was rerun because relevance judgments remain unverified.

The primary Streamlit topic flow is connected after explicit paper selection and analysis, and produces a structured downloadable report. Completeness depends on selected-paper availability; extraction/comparison/gap analysis is partly heuristic; the answer-support check is not semantic entailment verification; live Qwen and scholarly APIs remain untested. The mocked integration does not establish live model quality.

## Follow-up change

Updated `app.py` so the Scholarly discovery tab searches both OpenAlex and Crossref, labels result sources, retains results from the available source when the other returns a request error, and displays a partial-source warning. Updated `src/test_streamlit_app.py`; focused mocked discovery tests pass (2 passed, 16 deselected). The Multi-paper research workflow remains the place for accessible-PDF/abstract processing and evidence analysis. No live scholarly API was called during these tests.

## Recent-change review

On 2026-11-09, inspected `git diff` before making any corrections. `src/pdf_processor.py` has no diff; its PDF extraction docstrings and implementation are intact. A source scan found no shell commands in Python files. The discovery updates in `app.py` and related tests are intentional. The evaluation audit led to a targeted correction in `src/evaluation_metrics.py`, matching tests, and an output-label update in `evaluate_rag.py`. The specified `.venv` interpreter reports Python 3.12.10 and imports `pandas`, `requests`, `streamlit`, `torch`, and `pymupdf` successfully. Latest full pytest run: 95 passed, 0 failed, 0 skipped. No dependency installation or PDF processor correction was needed.

## Evaluation protocol

Plan 50 questions across five source-supported strata (RAG fundamentals/architectures; retrieval/ranking; reasoning/long context; health/education applications; academic research assistants), ten per stratum. Draft the queries only after inspecting actual source papers. Each row should record query ID/topic/query, expected relevant papers, graded paper judgments, supporting passage IDs and exact excerpts, expected answer points, DOI/page/chunk mapping, reviewer/date, and adjudication notes. Judge the fixed candidate pool on a 0–3 relevance scale and verify each positive and citation against source text. Freeze the same queries, corpus snapshot, and judgments for BM25, FAISS, and FAISS-top-50 plus CrossEncoder; use one documented chunk-to-paper aggregation and identical top-five cutoff. Keep unjudged records distinct and report conventional Precision@5 as unavailable when top-five judgments are incomplete. Score citation correctness, evidence faithfulness, and completeness using a separate human rubric; preserve per-query raw CSVs and measured runtime settings. No 50-question dataset or comparative result exists yet.

## Follow-up runtime and source-integrity audit (2026-11-10)

A full tracked-diff review confirmed the corrected source-catalog artifacts and exposed a workflow safety issue: the existing PDF title check reported a mismatch but still allowed the mismatched PDF chunks into evidence and citations. `build_research_corpus` now discards full-text pages on a title mismatch, keeps an indexed abstract as abstract-level evidence where present, and records `title_mismatch_review` plus an explanatory error. Added a regression test for the PLOS-record/different-PDF case. Updated stale source tests and the PDF smoke test to reflect that P001/P002 no longer have local PDF mappings and the PDF is now correctly P016. No PDF extraction implementation or unrelated app functionality was changed.

Main workflow stage map: topic search calls OpenAlex and Crossref; records are merged and a user selects up to eight (five default); analysis fetches PDF/abstract, extracts and chunks text, loads embedding and CrossEncoder models, builds an in-memory normalized FAISS index, retrieves and reranks evidence, invokes the answer generator or an extractive fallback, checks citation/source resolution, compares papers, extracts author phrases/potential gaps, drafts an outline, and downloads a structured Markdown report. Limits: search and analysis require separate user actions; metadata Crossref checks are opt-in; answer support uses exact-label/lexical checks, not semantic entailment; gap/comparison extraction uses phrase heuristics; scanned PDFs have no OCR; live Qwen was not verified. The current environment's Hugging Face request failed during pytest collection before model-backed integration could run.

Verification record: `.venv\Scripts\python.exe -m pytest -q` stopped during collection with `httpx.RemoteProtocolError: Server disconnected without sending a response` while `src.rag_pipeline` eagerly initialized SentenceTransformer. A subsequent interpreter check failed because `.venv\pyvenv.cfg` points to a missing base Python at `C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe`; `py -0p` found no installed Python. Current suite results are therefore incomplete (one collection error; test totals unavailable), not a pass. Earlier test results apply only to the earlier source state. Rerun all tests and the mocked/live demonstration only after restoring the configured Python interpreter/model availability.

The exact suite command was retried after the PDF mismatch regression fix. It now fails before process startup because the configured Python base executable is absent (`No Python at '"C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe'"`). The previous attempt in this turn had reached pytest but failed test collection on a Hugging Face `httpx.RemoteProtocolError`. No current complete test counts are available. `git diff --check` passed apart from Git's LF-to-CRLF notices. An active-source scan found no shell installation instructions embedded in Python modules.

## Python 3.12 restoration and current verification (2026-11-10)

The `.venv` was not broken. Its base interpreter path in `.venv/pyvenv.cfg` exists and is Python 3.12.10; sandbox restrictions initially blocked access. Using the exact `.venv\Scripts\python.exe`, imports for pandas, requests, Streamlit, Torch, PyMuPDF, FAISS, and Sentence Transformers all passed. Existing dependency versions satisfy `requirements.txt`; no dependencies were installed and no virtual environment was recreated.

The first full suite had 102 passes and two failures: a stale source count (9 rather than 8) and a real false acceptance in PDF title matching. The title check now relies on term overlap, and the mismatch regression fixture and stale corpus expectation were corrected. Focused mocked end-to-end workflow plus mismatch regression: 2 passed. Final full suite: **104 passed, 0 failed, 0 skipped, 0 collection errors** (286.20 seconds; Torch CPU thread counts limited). No test was removed or hidden.

Live OpenAlex/Crossref discovery for “Retrieval-Augmented Generation for Academic Research” returned eight deduplicated records and no source-call errors. Metadata completeness: all eight had a title, year, DOI; seven had authors; five had an abstract. Three PDFs were successfully downloaded, title-checked, extracted and chunked (102 chunks). Within the first five records selected by default, two were abstract-only and three lacked both an indexed abstract and PDF URL. The exact per-record results are appended in `PROJECT_PROGRESS.md`. This live check did not independently verify DOI landing pages or run live model-based embedding, reranking, and Qwen generation; those stages remain covered only by the mocked integration test, with live Qwen still unverified.

## Latest verification addendum (2026-11-10)

This addendum supersedes earlier statements in this audit that the configured Python base was unavailable or live Qwen had not been exercised. With approved execution access, the project interpreter reports Python 3.12.10 and the declared runtime dependencies import successfully. The complete latest suite passed: **106 passed, 0 failed, 0 skipped, 0 collection errors** (280.48 seconds with stable CPU thread limits).

The import-time SentenceTransformer/CrossEncoder initialization in `src.rag_pipeline` is now deferred until retrieval/reranking. `app.load_models()` explicitly initializes those lazy resources for Q&A, outline, multi-paper, and upload tabs. Live topic discovery returned 10 Crossref records but OpenAlex was rate-limited (HTTP 429); 5 usable records produced 3 full-text and 2 abstract evidence sources, 38 chunks, and 8 reranked evidence passages. Qwen2.5-0.5B loaded and generated, but its text did not pass the evidence/citation guard, so the app used its extractive fallback. The fallback verifier now recognizes only exact passage text with a matching source label; the latest full suite covers this correction.

The modular report assembly generated comparison, gaps/future-direction, outline, and reference sections. This does not establish semantic correctness of generated claims: Qwen was rejected in the live run, gap/comparison detection remains heuristic, and live OpenAlex is currently subject to a 429 response. No relevance accuracy or model-superiority claim is supported.


## Verification Addendum (2026-12-19)

- **Active verified corpus:** 10 papers, 616 chunks (`P003, P008, P011, P012, P013, P014, P016, P017, P018, P019`), FAISS `IndexFlatL2` aligned at 616 normalized 384-d vectors (`scripts/rebuild_verified_corpus_v2.py`; pre-migration backup in `dataset/processed/backup_before_v2_provenance_fix_20261219_053648`). All 10 active PDFs verified at page-1 title overlap `1.00`. Shifted copies of `P011`/`P012` and duplicate `paper_009.pdf` moved to `dataset/papers_quarantined/`; `*_verified.*` (6 papers / 233 chunks) and legacy `*_without_P009.*` remain untouched.
- **Implemented hardening:** Fixed `src/uploaded_documents.py` citation/bullet regexes; updated `src/rag_pipeline.py` (normalized DOI match, top-25 extra lexical cap, soft 3-chunk/paper cap, tightened within-paper dedup, mojibake cleanup); updated `src/llm_generator.py` (`MAX_NEW_TOKENS=256`, workbench/upload definition score fallback, preserved newlines, UTF-8 em-dash fix, verbatim fallback for non-`P003` gap passages); added `src/citation_validator.py` (metadata + lexical screening only, not NLI); hardened `src/paper_collector.py` and `src/academic_search.py` (streaming 40 MB cap, page-1 check, preserved `paper_number`, bounded OpenAlex 429/5xx retry, Crossref `mailto`); fixed `src/research_workflow.py`, `src/paper_drafter.py`, `src/topic_report.py`, `src/pdf_reports.py` (`import pymupdf as fitz`, dynamic gap-box height, Latin-1 safe text); upgraded `src/evaluation_metrics.py` and `src/evaluation_runner.py` (query L2-normalization, `ndcg_at_k`, stage timings, 4-system composite ablation); switched Streamlit UI (`.streamlit/config.toml` and `app.py`) to light mode with cached sidebar/DOI lookup and citation-screening expanders.
- **Automated tests (`reports/final_pytest_2026-12-19.txt`):** `See reports/final_pytest_2026-12-19.txt` (run with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
- **10-query live smoke check (`reports/e2e_10query_check_2026-12-19.md`):** Qwen-routed queries attempted: 4 | Accepted by exact-source guard: 0 | Extractive fallback used: 4.
- **4-system ablation (`evaluation_results/four_system_ablation_v2_20261219T063104991043Z.csv`):** Exploratory only (`V001-V003`, single judged positive `P003` per query; conventional P@5 and nDCG@5 remain unavailable until human judgments are completed in `evaluation_results/manual_judgment_pool_v2.csv`, which has 24 `PENDING` rows restricted to the 10 active IDs).

| System | Mean MRR (n=3, P003-only) | Retrieval (s) | Reranking (s) | Total (s) |
| :--- | ---: | ---: | ---: | ---: |
| BM25 | 0.5278 | 0.0189 | 0.0000 | 0.0189 |
| FAISS semantic | 0.4444 | 0.1554 | 0.0000 | 0.1554 |
| FAISS + Cross-Encoder | 0.7778 | 0.1554 | 20.5235 | 20.6789 |
| FAISS + Cross-Encoder + Composite | 0.8333 | 0.1554 | 20.6425 | 20.7979 |

- **Known caveats / open items:** Evaluation sample is small (`n=3`, `P003`-only); `manual_judgment_pool_v2.csv` requires human review before claiming P@5/nDCG@5 or system superiority; `EVALUATION` priority still shadows `METRIC` and excludes `F1` passages (preserved per existing tests); comparison/gap synthesis uses rule-based heuristics; citation validation is lexical/metadata screening (not NLI); scanned PDFs have no OCR; unused `pymupdf4llm 2.1` / `pymupdf_layout 2.1` conflict with pinned `pymupdf 1.28.2` in `.venv`; legacy standalone scripts (`src/reranker.py`, `src/retrieval.py`, `src/evidence_selector.py`, `src/embedding_generator.py`, `src/faiss_index.py`) retain cwd-relative paths and import-time side effects.


## Final Polish & Test Refresh (2026-12-20)

- **Full test suite (`reports/final_pytest_2026-12-20.txt`):** `118 passed in 250.38s (0:04:10)` (up from 117 on 2026-12-19 with new regression test `test_same_chunk_id_multiple_sentences_all_retained`).
- **Polish fixes applied (BOM-free):** `src/llm_generator.py` renders multi-sentence definitions as one Markdown bullet per sentence; `src/rag_pipeline.py` routes sentence splitting (L639, L1055, L1077) through `_split_preserving_abbrevs()` so `et al.` / `Sec.` citations stay intact (verified on `P018_P21_C1`); `src/citation_validator.py` retains all evidence items sharing a `chunk_id` (`ev_by_chunk` as list).
- **UI refinements:** `.streamlit/config.toml` saved UTF-8 without BOM; `app.py` CSS updated for white text on primary buttons, teal active-tab styling, compact sidebar metrics (`616` chunks / `10` papers), and top header clearance (`.block-container` padding-top `3.75rem`).
- **Verified live Q&A check (`What is Retrieval-Augmented Generation?`):** `Citations Checked: 3`, `Valid Citations: 3`, `Flagged: 0`, `Lexical Supported: 3/3`. Cold total `85.32 s` (`70.62 s` cached resource load + `14.05 s` active: `0.42 s` retrieval, `12.75 s` reranking, `0.88 s` selection, `0.00 s` answer generation); warm query `16.06 s`.
