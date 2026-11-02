# RAG-Based Academic Research Assistant

Streamlit research workbench for local-corpus Q&A, scholarly discovery, multi-paper comparison, evidence checks, research-gap screening, and evidence-first drafting.

## Run

From the project root in PowerShell:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

The existing `venv` expects Python 3.12. If creating a fresh environment, use Python 3.12, install the requirements, then run the same Streamlit command with that environment's Python. SentenceTransformer, CrossEncoder, and Qwen model weights are downloaded from Hugging Face when first needed; allow several GB of free disk/cache space and additional time. The first model load may be slow, especially on CPU.

## Workflows

- **Research Q&A:** asks questions against the existing processed corpus and shows retrieved passages with paper/page metadata.
- **Scholarly discovery / Multi-paper research:** searches OpenAlex and Crossref, lets you select records, attempts accessible PDF retrieval in memory, and labels abstract-only or unavailable content. No papers are silently added to the local dataset.
- **Uploaded PDFs:** upload one or more PDFs, assign a Research Paper, Conference Template, Dissertation Template, Project-report Template, Guidelines, or Reference Document role, then ask a question, compare papers, identify gaps, or choose a conference-paper, dissertation, project-report, literature-review, or structured-draft output. Template/reference files are excluded from research evidence. Uploads are processed in memory and are not persisted. Each PDF is limited to 40 MB.
- **Single and multi-paper reports:** one readable paper is labeled as a structured single-paper analysis; multiple readable papers are compared. PDF reports use landscape per-paper pages with evidence locations and clickable DOI/source links where supplied.
- **Reset controls:** Clear Question clears the Q&A input; New Search, New Outline, and New Research reset their corresponding task state. New Uploaded-PDF Task retains the selected files; Clear Upload Selection explicitly removes the session's current upload selection.
- **Exports:** comparison/single-paper analysis PDF and optional CSV, plus evidence-based draft PDF and Markdown.

## External services and configuration

- OpenAlex and Crossref discovery use their public APIs and do not require an API key. `OPENALEX_MAILTO` is optional for OpenAlex contact identification.
- PDF download availability depends on returned open-access links and provider restrictions. Abstracts are explicitly marked as abstracts.
- The app does not require an LLM API key; it uses the configured local Qwen model. Model-download access may be required the first time.
- OCR is not configured. PDFs with no extractable text are reported as unreadable/scanned; they are not treated as analyzed.

## Evaluation

Run the tests with:

```powershell
$env:HF_HUB_OFFLINE = '1'
.\venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

`python evaluate_rag.py` writes a new timestamped run under `evaluation_results/` and refuses to overwrite an existing run. The included relevance labels are sparse known positives; unjudged retrievals are not negatives, so scores must not be generalized to scholarly search quality. Run-level app coverage and lexical citation checks do not establish semantic entailment.

## Interpretation limits

Comparison and gap extraction use transparent phrase/keyword rules and require researcher review. Gap-oriented questions use query expansion and prioritize passages with explicit gap/limitation signals, but retrieval still needs scholarly judgment. DOI checks compare available metadata records but do not prove that a PDF is the version of record. Citation resolution and text overlap are not semantic claim verification. Template headings are extracted heuristically; visual PDF layout, exact page styling, and complex table structures are not reproduced. Unsupported draft sections are left empty rather than fabricated.

Keep original and verified datasets separate. Uploaded papers and newly discovered papers remain session-only unless a separate, explicit import workflow is implemented.
