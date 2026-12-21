# Project Progress

Updated: 2026-11-09

## Completed

- Inspected repository inventory, application entry point, requirements, README, principal workflow modules, test inventory, dataset artifacts, and existing evaluation files.
- Confirmed the repository starts clean and includes tracked processed chunks and FAISS indexes for the main app.
- Initial shell attempts could not resolve bare `python`; later direct execution of the requested `.venv` interpreter succeeded as Python 3.12.10.
- Installed all dependencies pinned in `requirements.txt` into `.venv`; verified imports of the core stack.
- Ran the full baseline test suite successfully: 93 passed, 0 failed, 0 skipped.
- Updated the Scholarly discovery tab to search OpenAlex and Crossref together, display each result's source, and report partial-source failures while retaining successful records.
- Added mocked Streamlit regression coverage for multi-source topic search and partial-source failures; focused tests: 2 passed, 16 deselected.
- Ran the full post-change suite: 94 passed, 0 failed, 0 skipped in 321.03 seconds.
- Re-inspected the current diff as requested. `src/pdf_processor.py` is unchanged and its original extraction docstrings/implementation are intact; a scan found no terminal-install or shell commands embedded in Python files. Current dependency verification with the specified interpreter passed; no installation was needed.
- Re-ran the exact requested full test command after dependency verification: 94 passed, 0 failed, 0 skipped in 225.80 seconds.
- Repeated interpreter verification: `sys.executable` resolved to the project `.venv\Scripts\python.exe`; imports of pandas, requests, streamlit, and torch succeeded.
- Re-ran the full test suite during the current review: 94 passed, 0 failed, 0 skipped in 233.31 seconds.
- Rechecked the source diff. No changes were needed in `src/pdf_processor.py`; its docstring is clean and implementation unchanged. No shell/install commands are present in Python source. The `app.py` and `src/test_streamlit_app.py` edits remain the intended multi-source discovery change and tests.
- Audited `src/evaluation_metrics.py`, `src/test_evaluation_metrics.py`, and `evaluate_rag.py`. Found `precision_at_k` was conditional judged-only precision despite its conventional name; changed the evaluator so conventional Precision@k is unavailable when any top-k result is unjudged, and judged-only precision is reported separately. Focused metrics tests: 3 passed.
- After the metric change, the full suite completed: 95 collected/executed, 95 passed, 0 failed, 0 skipped, 0 collection errors, in 230.73 seconds.
- Repeated the dependency verification: executable resolved to `C:\Users\HP\OneDrive\Desktop\RAG-Academic-Research-Assistant\.venv\Scripts\python.exe`; pandas, requests, streamlit, torch, and pymupdf imported successfully.
- Reran `evaluate_rag.py` after the metric correction. It wrote `evaluation_results/retrieval_evaluation_run_20261109T153009006708Z.csv`. Conventional Precision@5 is blank/unavailable for all three queries because the top-five results are not fully judged. Judged-only precision remains 1.0 for the single judged positive per query; Recall@5 is 1.0 each; MRR is 1.0, 1.0, 0.5. This remains a three-query run, not a comparison experiment.
- Ran `compileall` across `app.py`, `evaluate_rag.py`, and `src/`; it completed without syntax errors.
- Ran `evaluate_rag.py` on its existing three labeled cases. It completed and wrote `evaluation_results/retrieval_evaluation_run_20261109T143530941153Z.csv`; retrieved paper order, per-query latency, and metrics are in that raw CSV.
- Created `PROJECT_AUDIT.md` with module status, known risks, baseline result, dependency review, three-day plan, and likely edit list.

## Baseline test result (user requested)

Command attempted exactly as requested:

```powershell
python --version
python -m pytest -q
```

The first invocation via bare `python` did not start because that alias was not in this tool's shell PATH. Exact PowerShell error:

```text
python : The term 'python' is not recognized as the name of a cmdlet, function, script file, or operable program.
Check the spelling of the name, or if a path was included, verify that the path is correct and try again.
```

The requested interpreter was then run with the necessary execution permission: `.venv\Scripts\python.exe` reports Python 3.12.10. Before dependency installation, collection identified pandas and Streamlit as missing, and Torch failed to load its native `_C` extension (`ImportError: DLL load failed while importing _C: The specified module could not be found.`). The existing pinned requirements were installed into `.venv` using the exact interpreter. Pip completed successfully but warned that pre-existing, unused `pymupdf4llm 2.1` and `pymupdf-layout 2.1` require PyMuPDF 2.1 while the project pins PyMuPDF 1.28.2. Project code does not import either package. The requested full test run then completed:

```text
93 passed in 286.55s (0:04:46)
```

| Measure | Result |
|---|---:|
| Tests collected | 93 |
| Passed | 93 |
| Failed | 0 |
| Skipped | 0 |

The initial collection errors were resolved by installing the declared project dependencies; the full suite then completed successfully. Import verification also passed for pandas 3.0.5, Torch 2.14.0+cpu, requests, Streamlit 1.64.0, PyMuPDF 1.28.2, FAISS 1.15.1, Sentence Transformers, and Transformers. No source code or requirements pins were changed for this baseline run.

## Current status

The exact `.venv` interpreter works when invoked directly. Its resolved path is `C:\Users\HP\OneDrive\Desktop\RAG-Academic-Research-Assistant\.venv\Scripts\python.exe`; requested dependency imports passed. The latest suite after the evaluation-metric correction passed (95 passed, 0 failed, 0 skipped). Live API workflows, deployed cloud behavior, and full evaluation remain unverified.

### Measured retrieval run and interpretation

The existing evaluator has 3 questions. Each has one known relevant and judged paper ID (`P003`); the system retrieved it in the top five for all three. In the corrected run, conventional Precision@5 is unavailable because other top-five results are unjudged; judged-only precision is 1.0 for each. Recall@5 = 1.0 each; MRR = 1.0, 1.0, and 0.5. The latest run is `evaluation_results/retrieval_evaluation_run_20261109T153009006708Z.csv`. Measured latencies were 7.617, 13.120, and 9.791 seconds (mean 10.176 seconds including candidate retrieval and reranking). This small single-positive set cannot support comparative performance claims. No BM25 or semantic-only baseline was measured.

### Evaluation dataset and experiment protocol (planned; no labels fabricated)

- Target 50 questions: 10 each in five strata supported by the current corpus—RAG fundamentals/architectures, retrieval and ranking, RAG reasoning and long-context behavior, domain applications (health/education), and academic research assistants.
- Draft queries only after inspecting source papers. Each row will contain a stable question ID, topic, query, expected relevant paper IDs, relevant passage IDs and exact supporting excerpts, expected answer points, DOI/page/chunk source identifiers, reviewer, review date, and adjudication notes.
- Judge a fixed candidate paper pool for every query on a graded 0–3 relevance scale (0 not relevant, 1 tangential, 2 relevant, 3 highly relevant). Verify every positive against its source passage and verify citation identity/DOI and page/chunk mapping. Keep unjudged results explicit.
- Freeze identical questions, corpus snapshot, and relevance judgments for BM25, FAISS semantic retrieval, and FAISS top-50 plus CrossEncoder reranking. Deduplicate chunk hits to papers using one fixed rule and use the same top-five cutoff. Compute P@5, Recall@5, MRR, and nDCG@5 only where required judgments exist; do not treat unjudged results as negatives.
- Assess answer citation correctness, evidence faithfulness, and completeness separately with a recorded human rubric using the same query/evidence set. Record retrieval/generation latency and model/machine configuration. Preserve raw per-query CSVs before summaries or plots.
- No 50-question file or comparative score is claimed. Next implement a versioned evaluation schema and three-system runner that consumes reviewed labels; populate those labels from source review before comparison runs.

## Next actions

1. Complete manual judgments for the pending worksheet, including relevant and nonrelevant grades with source passages and DOI verification; only then expand the fair BM25/FAISS/reranker experiment.
2. Verify live OpenAlex/Crossref, accessible PDF retrieval, and Qwen generation in the target environment; current integration coverage is mocked.
3. Refine keyword-based synthesis and report evidence review, then assess deployment constraints and prepare dissertation results from measured data.

## Not yet complete

- Live scholarly API and full-model runtime verification.
- Approximately 50 manually reviewed research questions and judged evidence.
- Adequately powered BM25 vs. FAISS vs. reranked FAISS comparison; only an exploratory 3-question/9-row run exists.
- Verified deployment and dissertation results package.

## Current end-to-end work (2026-11-09)

- Added an initial evaluation question bank at `evaluation/questions_pending.csv` (20 questions across five topics) and `evaluation/annotation_worksheet.csv` (300 query-paper pairs from the project's 15-paper scholarly corpus). All unverified relevance grades, evidence references, and citation checks are `PENDING`; no labels were auto-assigned.
- Added `evaluation/verified_queries.csv` with three source-backed questions asserted by corpus tests and checked chunk references. This is the only query set run in the comparison; all have P003 as a verified positive and other candidate papers remain unjudged.
- Added a shared-corpus BM25, FAISS semantic, and FAISS + CrossEncoder runner and ran it using the project models on 586 chunks. Actual result: 3 verified questions, 9 query/system rows, saved at `evaluation_results/three_system_comparison_20261109T164626254010Z.csv`. Conventional P@5 is unavailable because top-five labels are incomplete. Judged-only precision is reported separately. This small positive-only sample does not support comparative performance claims.
- Updated the multi-paper workbench retrieval in `src/research_workflow.py` to use an in-memory FAISS index with optional CrossEncoder reranking, and added author-stated future-direction extraction with cited evidence. `app.py` now offers a downloadable structured topic research report assembled from selected evidence, paper comparisons, attributed gaps/directions, outline, and DOI references; source types are distinguished as full text or abstract.
- Added a mocked Streamlit integration test using OpenAlex and Crossref responses and a generated sample PDF, running discovery through analysis/report output and checking PDF evidence provenance. Model generation is mocked in this test; it does not establish that the live Qwen model succeeds.
- Regression checks exposed incomplete-judgment P@5 reporting; it now returns unavailable unless all five results have judgments. Focused runner/workbench tests passed (2 passed). The first unconstrained full-suite attempt suffered a native Torch access violation during the existing long-context CrossEncoder test and exited without a pytest summary. That test passed alone with CPU thread counts limited (1 passed in 76.77s). The full suite then passed with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`: **99 collected, 99 passed, 0 failed, 0 skipped** in 326.15 seconds. The thread-limited invocation is the verified result; the initial unconstrained run remains a native runtime failure.

### Workflow audit findings

Topic input and OpenAlex/Crossref discovery connect in the Streamlit multi-paper workbench. Selected results are deduplicated, metadata and abstracts retained, accessible PDFs downloaded in memory, PDF pages processed and chunked, and abstract-only records kept explicitly labeled. Retrieval/reranking uses FAISS and the local CrossEncoder; the generator uses the configured project pipeline with a cited extractive fallback on failure. Citations map to paper IDs, pages, chunks, and supplied DOI. Paper comparisons, heuristic gap analysis, and an outline flow into the structured report.

Remaining limitations: live API behavior and publisher PDF coverage are not established by the mocked integration; actual Qwen generation was not exercised by that integration test; comparison and gap fields use keyword heuristics and require human source review; citation resolution does not prove semantic entailment; OCR is unavailable for scanned PDFs; and the workbench analyzes records selected by the user rather than autonomously deciding the literature set. No scholarly claims are fabricated or marked verified without source checks.

## Verified citation corrections and review batch Q006–Q010 (2026-11-10)

- Verified P002 against the official PLOS record: *Retrieval augmented generation for large language models in healthcare: A systematic review*, Lameck Mbangula Amugongo, Pietro Mascheroni, Steven Brooks, Stefan Doering, and Jan Seidel; published June 11, 2025 in *PLOS Digital Health* 4(6), e0000877; DOI `10.1371/journal.pdig.0000877`. The catalog now links to the official PLOS landing page. The two local PDFs previously labeled P001/P002 actually contain *A RAG-Based Institutional Assistant*, confirmed against its official arXiv record (Gustavo Kuratomi, Paulo Pirozelli, Fabio G. Cozman, Sarajane M. Peres; 2025; DOI `10.48550/arXiv.2501.13880`). One copy is mapped correctly as new corpus record P016; the duplicate is preserved in `dataset/papers_quarantined/`. Seventeen incorrect P001 chunk labels were removed; seventeen P002 chunks were correctly reassigned to P016. P001/P002 now have no local PDF/chunk mapping, so PLOS text is not attributed to the unrelated arXiv PDF.
- Corrected P011 title, author list, DOI URL, and publication URL in both metadata catalogs and verified chunk provenance against the official ACL Anthology record. The authoritative author list includes Yaozu Wu and Xiao Luo; the previous catalog had Yu-Sian Wu and Xiao Ping Luo. The downloaded PDF retains an earlier display title; the official ACL title is used for citations. Correction history and file hashes are recorded in `dataset/processed/source_mapping_audit.csv`.
- Rebuilt the main FAISS IndexFlatL2 artifact from the retained aligned embeddings after source-label correction: current `chunks.csv`, `embeddings.npy`, and FAISS index each contain 569 rows/vectors. Added four source-mapping regression tests; **4 passed**. The mocked Streamlit topic-to-report integration passed on rerun (**1 passed, 42.39s**); an earlier attempt failed, so the AppTest duration remains a possible transient.
- Prepared Q006–Q010 candidate review files with 17 candidate judgments, official links, abstract paraphrases, project evidence references, rationales, and approve/reject/revise fields. Every proposed grade remains `PENDING HUMAN REVIEW`; the existing pending worksheet and first review batch were preserved. No final evaluation was run.
- The earlier 3-query/9-row comparison used the pre-correction 586-chunk corpus, which contained wrongly attributed P001/P002 chunks. Preserve its CSV as historical output, but treat it as superseded and unsuitable for results on the corrected corpus. Do not rerun comparison until relevance judgments are human-verified.

### Current Streamlit report workflow audit

Entering a topic starts OpenAlex/Crossref discovery; the user then selects up to eight returned papers and starts analysis. The workbench merges duplicate records, retains metadata and indexed abstracts, attempts accessible PDF downloads, extracts/chunks PDF text, and marks abstract-only evidence separately. It embeds selected chunks, searches an in-memory FAISS cosine index, optionally reranks with the local CrossEncoder, and calls the configured answer generator (Qwen-backed where the generator routes to Qwen) with an extractive cited fallback on error. The result view offers a structured downloadable report, source-linked evidence, paper comparison, author-phrase gap/future-direction detection, suggested questions, outline, and DOI references.

The structure is connected end to end after the user takes the selection/analyze steps, but the report is not guaranteed to be complete or independently validated: inaccessible papers can be abstract-only/unavailable; comparison and gap extraction are heuristic; candidate questions are derived from detected phrases; DOI checks are optional; lexical citation-support checks do not establish semantic entailment; and live Qwen/API operation has not been exercised. The mocked integration verifies the application path, not live external services or model quality.

## Latest workflow/source audit (2026-11-10)

### Diff review and corrections

Reviewed the complete tracked diff, including `app.py`, the PDF processor, research workflow, evaluation metrics/runner, Streamlit tests, metadata catalogs, chunk/index artifacts, and prior source-mapping edits. The P001/P002 PDF removals and P016 remapping are consistent with the source audit; 17 P001 duplicate rows were removed, 17 P002 rows were reassigned to P016, and the aligned corpus/index size is 569. P011 metadata updates match the recorded ACL correction. The metric change distinguishes conventional Precision@k (unavailable when top-k judgments are incomplete) from judged-only precision. `src/pdf_processor.py` has no new diff and no accidental shell commands were found in active Python source. CSV formatting was normalized back to the prior quoting style after a temporary inspection-only reserialization expanded the diff.

### Workflow trace for “Retrieval-Augmented Generation for Academic Research”

- Topic input and OpenAlex/Crossref discovery are connected in the multi-paper workbench. Discovery merges duplicate DOI/title records and retains abstracts and PDF links when returned. Crossref DOI verification is an explicit later action, not automatic at discovery.
- The user selects up to eight records; five are selected by default, then presses “Retrieve and analyze selected papers.” Thus the full report is not generated by topic entry alone; it requires search, selection, and analysis.
- Accessible PDFs are fetched in memory, text is extracted page-wise, and content is chunked. Records without a usable PDF fall back to a labeled indexed abstract; missing text is marked unavailable. OCR is not configured.
- The workbench loads `src.rag_pipeline`, which eagerly loads the corpus and SentenceTransformer/CrossEncoder models. In this environment collection of `src/test_rag_definition.py` failed while that import attempted a Hugging Face model request. The exact exception was `httpx.RemoteProtocolError: Server disconnected without sending a response.` No live Qwen result was verified.
- Selected passages are embedded and placed into a per-analysis FAISS inner-product index after L2 normalization (cosine ranking); the optional CrossEncoder reranks the top candidate pool. Evidence citations carry source ID, page/abstract label, title, DOI and chunk identity.
- The report combines the generated or extractive fallback answer, paper-level quoted comparison, phrase-detected explicit gaps/future directions, review-labeled proposed questions, outline and references. Gap, field and answer-support checks are heuristics; paraphrase entailment is not verified. DOI metadata checks are opt-in Crossref comparisons.

### Corrective code change

`src/research_workflow.py` now excludes PDF text when the first page title is judged a mismatch. It retains an indexed abstract if available, marks `metadata_check` as `title_mismatch_review`, and records why the PDF was excluded. A regression test covers this behavior. The PDF extraction smoke test now uses correctly mapped P003 instead of removed P001. The legacy P001/P002 corpus test now asserts that those IDs have no active chunks and that the verified PDF/chunks belong to P016. The report module's quote punctuation was cleaned to plain ASCII to avoid garbled rendered text.

### Test attempt and limitation

The requested `.venv\Scripts\python.exe -m pytest -q` attempt stopped during collection with one collection error from the Hugging Face `RemoteProtocolError`; no complete-suite passed/failed/skipped totals are available from that run. A follow-up `.venv\Scripts\python.exe --version` and targeted test attempt failed before Python startup with `No Python at '"C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe'"`. `py -0p` reports `No installed Pythons found!`. Do not treat the earlier 99-pass run as verification of the current code. The corrected source and integration tests remain unexecuted in the current environment.

### Current end-to-end status

Mocked API/PDF workflow coverage exists from an earlier passing focused run (the model pipeline and generation were mocked). The real API/model demonstration was not completed in this turn. Source discovery, PDF collection, extraction, chunking, FAISS retrieval, reranking, answer generation, citation screening, synthesis, comparisons, gaps, and outline are wired in the app, but full runtime success is not established. The newly detected PDF/metadata mismatch risk is now guarded in code. Remaining blockers are restoration of the Python 3.12 base interpreter at the path configured by `.venv`, model availability/network access, and rerunning the complete test suite plus the mocked end-to-end integration test.

### Post-correction rerun attempt

After the mismatch guard and stale-test updates, the exact requested command was retried: `.venv\Scripts\python.exe -m pytest -q`. It did not start Python and returned exactly: `No Python at '"C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe'"`. This is the current result; no pass/fail/skip totals can be recorded for the corrected tree. The earlier collection attempt ended with one collection error (Hugging Face `RemoteProtocolError`), and is not a valid completion. `git diff --check` reports no whitespace errors; Git only emitted expected LF-to-CRLF working-copy warnings. Active Python source scan found no embedded package-install or shell commands.

## Python environment restoration and workflow verification (2026-11-10)

### Environment

Inspected `.venv/pyvenv.cfg`: it points to `C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe`, version 3.12.10. The base executable exists; it was inaccessible from the restricted command sandbox, not missing or corrupt. With approved access, both the base executable and `.venv\Scripts\python.exe` report Python 3.12.10. The existing environment was retained; no venv recreation or package installation was needed. `requirements.txt` was preserved. Using the exact project interpreter, imports passed: pandas 3.0.5, requests 2.34.2, Streamlit 1.64.0, Torch 2.14.0+cpu, PyMuPDF 1.28.2, FAISS 1.15.1, Sentence Transformers 6.1.0.

### Tests

The first full test run completed with 102 passed and two failures. One expectation still counted nine local mapped PDFs instead of eight after the P001/P002 correction. The other found that the title comparison could accept unrelated PDF text due to SequenceMatcher against an entire page. I removed that brittle similarity condition, retained term-overlap verification, fixed the stale expected count, and improved the unrelated-PDF fixture. Focused tests then passed (2 passed): the mismatched-PDF fallback test and mocked end-to-end Streamlit workflow. The latter mocked OpenAlex/Crossref, PDF bytes, embedding, reranking, and answer generation, and verified report/citation output.

Final full command (CPU thread limits enabled for Torch): `.venv\Scripts\python.exe -m pytest -q` — **104 passed, 0 failed, 0 skipped, 0 collection errors** in 286.20 seconds. No tests were removed or skipped.

### Live scholarly discovery

Queried OpenAlex and Crossref for “Retrieval-Augmented Generation for Academic Research” using the project search function. Both source calls returned successfully; source error list was empty. Eight deduplicated records were returned:

1. *AI-Research-Paper-Agent: A Retrieval-Augmented Generation Tool for Academic Literature Review* (2026, Awais Ur Rehman; DOI 10.5281/zenodo.21080395; abstract, no PDF URL).
2. *DocuMind: A Two-Stage Retrieval-Augmented Generation System for Academic Research Paper Question Answering* (2026, five authors; DOI 10.65521/ijacect.v15i1.2347; abstract, no PDF URL).
3. *Implementation of an Academic Information Chatbot Based on Retrieval-Augmented Generation (RAG) Using LLaMA 3.1* (2026, two authors; DOI 10.21070/ups.9995; no abstract/PDF URL).
4. *A Large Language Model and Retrieval-Augmented Generation System to Assist with Undergraduate Academic Advising* (2026, Spencer Au; DOI 10.36837/chapman.000736; no abstract/PDF URL).
5. *EduRAG: A Multi-Format Retrieval-Augmented Generation Assistant for Academic Question Answering* (2026; DOI 10.64388/irev9i10-1716796; no author list, abstract, or PDF URL).
6. *Comparing FAQ-Based and Retrieval-Augmented Generation Chatbots for Academic Service Question Answering* (2026, three authors; DOI 10.70609/g-tech.v10i3.10019; abstract and PDF).
7. *Prospects of Retrieval Augmented Generation (RAG) for Academic Library Search and Retrieval* (2025, seven authors; DOI 10.5860/ital.v44i2.17361; abstract and PDF; merged OpenAlex/Crossref record).
8. *A Retrieval-Augmented Generation Framework for Academic Literature Navigation in Data Science* (2024, three authors; DOI 10.48550/arxiv.2412.15404; abstract and PDF).

All eight records had title, year, and DOI fields; seven had author lists and five had abstracts. A three-record full-text retrieval/extraction check succeeded: the PDFs for records 6–8 downloaded, passed the title identity check, and produced 102 chunks total. The five default-selected records yielded two abstract-only records and three unavailable records; those three produced the exact content errors “no PDF URL or indexed abstract was returned.” These are source metadata/results as returned by the APIs, not independent DOI/publisher validation. The first live-report attempt hit a Windows console Unicode encoding error while printing a Turkish author name; rerunning with UTF-8 output completed successfully.

The live check covered discovery, metadata, abstract availability, and PDF extraction; it did not run the embedding/reranking/Qwen pipeline against live records. The mocked integration is the verified end-to-end application test for those later stages.

## Current verification and workflow fix (2026-11-10)

- Process inspection found no running Python, pytest, Streamlit, or Git publication job. The only persistent PowerShell processes were the user's VS Code interactive shells. No GitHub operations were performed in this project phase.
- In the restricted shell, `.venv\Scripts\python.exe` could not start because access to the base interpreter was blocked. With approved execution access, the exact interpreter reported Python 3.12.10, resolved to the project `.venv\Scripts\python.exe`, and imported pandas, requests, Streamlit, Torch, PyMuPDF, FAISS, and Sentence Transformers successfully. No environment or dependency files were changed.
- Before source changes, `.venv\Scripts\python.exe -m pytest -q` completed with **104 passed, 0 failed, 0 skipped, 0 collection errors** in 219.34 seconds.
- `src.rag_pipeline` previously loaded SentenceTransformer and CrossEncoder weights at module import, which could make test collection and app startup depend on Hugging Face availability. It now loads the local chunk CSV and aligned FAISS index at import, preserving existing data access, and defers model class/weight initialization until retrieval or reranking is requested.
- `HF_HUB_OFFLINE=1` import smoke check passed: local corpus and FAISS index both contained 569 rows/vectors, while embedder and reranker remained unset. After the change, the full suite completed with stable Torch CPU thread limits: **104 passed, 0 failed, 0 skipped, 0 collection errors** in 310.53 seconds.
- Live Qwen generation was not run in this update. Model downloads are still needed the first time Q&A retrieval/reranking runs without cached weights. Live scholarly and later-stage report checks remain as noted above.
## Latest verification addendum (2026-11-10)

This addendum supersedes earlier entries that described Python 3.12 as unavailable or the live Qwen path as untested.

- With approved execution access, the exact `.venv\Scripts\python.exe` reports Python 3.12.10 and imports pandas, requests, Streamlit, Torch, PyMuPDF, FAISS, and Sentence Transformers. The environment itself was not changed.
- A pre-change full run completed with **104 passed, 0 failed, 0 skipped**. After deferring SentenceTransformer/CrossEncoder initialization until a query is made, the full suite passed with CPU thread limits: **104 passed, 0 failed, 0 skipped**. After connecting Streamlit's shared loader to that lazy initializer and fixing long fallback citation validation, the latest full run completed with **106 passed, 0 failed, 0 skipped, 0 collection errors** in 280.48 seconds. Focused UI and citation tests also passed.
- Live discovery for `Retrieval-Augmented Generation for Academic Research` returned 10 Crossref records; OpenAlex returned HTTP 429 Too Many Requests. Metadata fields present: 10/10 titles, years, and DOIs; 8/10 author lists; 5/10 abstracts; 3/10 PDF URLs. Five records with returned text/PDF links were analyzed: 3 PDF full texts and 2 indexed abstracts yielded 38 chunks without collection errors.
- Live embedding generation, FAISS retrieval, and CrossEncoder reranking completed and returned 8 evidence passages across 3 records. Qwen2.5-0.5B-Instruct weights loaded and generation ran on CPU, but its output failed the exact citation/text grounding check. The application returned its extractive evidence fallback. The live report assembly contained comparison, author-gap/future-direction, outline, and reference sections.
- The live fallback initially displayed `unsupported or citation unresolved` because the checker compared long extractive passages against the prompt-truncated evidence text. Updated `verify_answer_support` to validate each fallback bullet against the original full passage and its exact source label. A regression test verifies accepted exact long extracts and rejects an added unsupported claim. The full 106-test suite passed after this fix.
- Live Qwen did not produce an accepted grounded answer in this demonstration; the extractive fallback was used. OpenAlex's 429, heuristic gap/comparison extraction, limited PDF coverage, lack of OCR, and the absence of human-verified relevance judgments remain limitations. No accuracy or superiority claim is made.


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
