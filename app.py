import streamlit as st
import os
import time
import pandas as pd
import requests


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Academic Research Assistant",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# Custom Styling
# --------------------------------------------------

st.markdown(
    """
    <style>

    :root {
        --research-navy: #f1f5f9;
        --research-teal: #2dd4bf;
        --research-paper: #111827;
        --research-panel: #182235;
        --research-card: #1e293b;
        --research-ink: #f1f5f9;
        --research-muted: #a7b1c2;
        --research-border: #334155;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp { background: var(--research-paper); color: var(--research-ink); }
    .block-container { padding: 2.15rem 2.6rem 3rem; max-width: 1500px; }
    [data-testid="stHeader"] { background: var(--research-paper); }
    .main-title { font-size: 2.05rem; line-height: 1.2; font-weight: 680; color: #f1f5f9; letter-spacing: -.025em; margin: 0 0 .4rem; }
    .subtitle { font-size: 1rem; line-height: 1.55; color: var(--research-muted); margin-bottom: 1.55rem; max-width: 760px; }
    h1, h2, h3, h4 { color: #e6edf5; letter-spacing: -.012em; }
    h2 { padding-top: .15rem; }
    p, label, [data-testid="stMarkdownContainer"] { line-height: 1.58; color: var(--research-ink); }
    [data-testid="stCaptionContainer"], small { color: var(--research-muted) !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--research-border); }
    [data-testid="stTabs"] button[data-baseweb="tab"] { color: #a7b1c2; font-weight: 550; padding: .65rem .9rem; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: var(--research-teal); border-bottom-color: var(--research-teal); }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: var(--research-teal); }
    div.stButton > button, div.stDownloadButton > button { border-radius: .45rem; border: 1px solid #475569; color: #e2e8f0; background: #243247; font-weight: 600; min-height: 2.55rem; transition: background-color .12s ease, border-color .12s ease; }
    div.stButton > button:hover, div.stDownloadButton > button:hover { border-color: #5b748c; color: #fff; background: #2b3a50; }
    div.stButton > button[kind="primary"] { background: #0f766e; border-color: #0f766e; color: #f8fafc; }
    div.stButton > button[kind="primary"]:hover { background: #0d665f; border-color: #0d665f; color: #fff; }
    div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 2px solid #2dd4bf; outline-offset: 2px; }
    [data-testid="stMetric"] { background: var(--research-card); padding: .8rem .95rem; border: 1px solid var(--research-border); border-radius: .55rem; box-shadow: 0 1px 3px rgba(0,0,0,.16); }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: var(--research-ink); }
    [data-testid="stExpander"] { background: var(--research-card); border: 1px solid var(--research-border); border-radius: .55rem; }
    [data-testid="stDataFrame"] { width: 100%; border: 1px solid var(--research-border); border-radius: .45rem; overflow-x: auto; }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div { border-radius: .45rem; background-color: var(--research-card); color: var(--research-ink); border-color: #475569; }
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: #151f30; border-right: 1px solid var(--research-border); }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 1.05rem; color: #e6edf5; }
    [data-testid="stSidebar"] [data-testid="stMetric"] { padding: .55rem .7rem; box-shadow: none; }
    [data-testid="stAlert"] { border-radius: .5rem; background: var(--research-panel); color: var(--research-ink); }
    [data-testid="stFileUploader"] { background: var(--research-panel); border: 1px dashed #52647b; border-radius: .6rem; padding: .45rem; }
    [data-testid="stFileUploader"] button { color: #e2e8f0; }
    .evidence-box { padding: 1rem; border-radius: .55rem; border: 1px solid var(--research-border); background: var(--research-card); margin-bottom: .75rem; }
    @media (max-width: 900px) { .block-container { padding: 1.4rem 1.3rem 2.5rem; } }
    @media (max-width: 700px) { .block-container { padding: 1rem .8rem 2rem; } .main-title { font-size: 1.65rem; } [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0; } [data-testid="stTabs"] button[data-baseweb="tab"] { padding: .55rem .5rem; font-size: .88rem; } }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH = os.path.join(BASE_DIR, "dataset", "processed", "chunks.csv")


# --------------------------------------------------
# Load Models
# --------------------------------------------------

@st.cache_resource
def load_models():
    from src import rag_pipeline

    return rag_pipeline


def _clear_question():
    st.session_state["research_question"] = ""


def _set_question_suggestion(question):
    st.session_state["research_question"] = question


def _reset_discovery():
    st.session_state["discovery_topic"] = ""
    st.session_state.pop("openalex_results", None)
    st.session_state.pop("openalex_error", None)


def _reset_workbench():
    st.session_state["workbench_topic"] = ""
    st.session_state["workbench_question"] = ""
    st.session_state["workbench_claim"] = ""
    st.session_state["workbench_limit"] = 12
    for key in ("workbench_results", "workbench_analysis", "workbench_search_errors", "workbench_claim_result", "workbench_crossref_checks", "workbench_availability"):
        st.session_state.pop(key, None)
    for key in ("workbench_selected", "workbench_citations"):
        st.session_state.pop(key, None)


def _reset_gap_outline():
    st.session_state["draft_topic"] = ""
    st.session_state["draft_questions"] = (
        "What is the topic and how is it defined?\n"
        "What methods and evaluation approaches are reported?\n"
        "What author-stated research gaps and challenges are reported?\n"
        "What future directions are proposed?"
    )
    for key in ("draft_evidence", "draft_retrieval_errors"):
        st.session_state.pop(key, None)


def _reset_upload_form():
    st.session_state["upload_question"] = ""
    st.session_state["upload_task"] = "Answer a question"
    st.session_state["upload_template"] = "No template"
    st.session_state.pop("uploaded_analysis", None)
    st.session_state.pop("uploaded_processing_report", None)


def _clear_upload_selection():
    st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
    st.session_state["upload_question"] = ""
    st.session_state["upload_task"] = "Answer a question"
    st.session_state["upload_template"] = "No template"
    st.session_state.pop("uploaded_analysis", None)
    st.session_state.pop("uploaded_processing_report", None)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    '<div class="main-title">RAG-Based Academic Research Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Evidence-grounded academic research and literature analysis'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.markdown("### Academic Research Assistant")
    st.caption("Local research workspace")
    st.divider()
    st.header("System Information")

    st.write("**Embedding Model**")
    st.write("all-MiniLM-L6-v2")

    st.write("**Vector Database**")
    st.write("FAISS")

    st.write("**Reranker**")
    st.write("MS MARCO MiniLM")

    st.write("**LLM**")
    st.write("Qwen2.5-0.5B-Instruct")

    st.divider()

    st.write("**Current Dataset**")

    try:
        dataset_preview = pd.read_csv(CHUNKS_PATH)

        st.metric(
            "Document Chunks",
            len(dataset_preview)
        )

        st.metric(
            "Papers",
            dataset_preview["paper_id"].nunique()
        )

    except Exception:
        st.warning("Dataset could not be loaded.")


pipeline = None


ask_tab, discovery_tab, draft_tab, workbench_tab, upload_tab = st.tabs(
    ["Research Q&A", "Scholarly discovery", "Gap synthesis & paper outline", "Multi-paper research", "Uploaded PDFs"]
)

with ask_tab:
    st.subheader("Ask a Research Question")
    st.caption("Ask questions about the processed academic corpus and review the supporting passages and source locations.")
    st.markdown("**Quick start**")
    suggestions = [
        ("Summarize Paper", "Summarize the key contributions and findings of the most relevant paper."),
        ("Find Research Gaps", "What research gaps or limitations are explicitly reported in the relevant papers?"),
        ("Explain Methodology", "Explain the methodology used in the relevant research papers."),
        ("Find Datasets", "Which datasets are used in the relevant papers, and how are they described?"),
        ("Explain Evaluation Metrics", "Which evaluation metrics are reported, and what do they measure?"),
    ]
    suggestion_columns = st.columns(5)
    for column, (label, suggested_question) in zip(suggestion_columns, suggestions):
        column.button(
            label,
            key=f"suggest_{label.lower().replace(' ', '_')}",
            on_click=_set_question_suggestion,
            args=(suggested_question,),
            width="stretch",
        )
    query = st.text_area(
        "Enter your academic research question:",
        placeholder="Example: What is Retrieval-Augmented Generation?",
        height=100,
        key="research_question",
    )
    st.button("Clear Question", key="clear_research_question", on_click=_clear_question)

    if st.button(
        "Generate Research Answer",
        type="primary",
        width="stretch",
        key="generate_research_answer",
    ):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            start_time = time.perf_counter()
            resource_load_seconds = 0.0
            try:
                with st.spinner("Retrieving evidence and preparing an answer..."):
                    resource_start = time.perf_counter()
                    pipeline = load_models()
                    resource_load_seconds = time.perf_counter() - resource_start
                    result = pipeline.answer_question(query)
            except Exception as error:
                st.error(f"The research question could not be answered: {error}")
            else:
                evidence = result["evidence"]
                st.divider()
                st.subheader("Grounded Research Answer")
                st.caption(result.get("answer_origin", "Answer provenance unavailable"))
                st.write(result["answer"])
                st.subheader("Evidence & Citations")
                if evidence:
                    for rank, item in enumerate(evidence, start=1):
                        with st.expander(
                            f"Evidence {rank} — "
                            f"{item['paper_id']} | Page {item['page']}",
                            expanded=True,
                        ):
                            st.write(f"**Paper ID:** {item['paper_id']}")
                            st.write(f"**Page:** {item['page']}")
                            st.write(f"**Chunk ID:** {item['chunk_id']}")
                            st.write(f"**Title:** {item['title']}")
                            st.write(f"**Authors:** {item['authors']}")
                            st.write(f"**Year:** {item['year']}")
                            if item.get("doi"):
                                st.write(f"**DOI:** {item['doi']}")
                            if item.get("paper_url"):
                                st.markdown(f"[Paper link]({item['paper_url']})")
                            st.markdown("**Retrieved Evidence:**")
                            st.write(item["text"])
                else:
                    st.warning("No suitable evidence was found for this question.")

                elapsed_time = time.perf_counter() - start_time
                st.subheader("Retrieval Statistics")
                col1, col2, col3 = st.columns(3)
                col1.metric("Corpus Chunks", pipeline.index.ntotal)
                col2.metric("Evidence Selected", len(evidence))
                col3.metric("Response Time", f"{elapsed_time:.2f} sec")
                timings = result.get("timings", {})
                with st.expander("Pipeline stage timings", expanded=False):
                    st.caption("Resource loading is cached within the app process; the first question may include local model and corpus initialization.")
                    timing_columns = st.columns(5)
                    timing_columns[0].metric("Resource load", f"{resource_load_seconds:.2f} sec")
                    timing_columns[1].metric("Retrieval", f"{timings.get('retrieval_seconds', 0):.2f} sec")
                    timing_columns[2].metric("Reranking", f"{timings.get('reranking_seconds', 0):.2f} sec")
                    timing_columns[3].metric("Evidence selection", f"{timings.get('selection_and_cleaning_seconds', 0):.2f} sec")
                    generation_time = (
                        f"{timings['answer_generation_seconds']:.2f} sec"
                        if "answer_generation_seconds" in timings
                        else "Skipped (no evidence)"
                    )
                    timing_columns[4].metric("Answer generation", generation_time)
                st.subheader("RAG Pipeline")
                st.info(
                    "Research Question → Semantic Retrieval → Reranking → "
                    "Evidence Selection → Grounded Answer"
                )

with discovery_tab:
    st.subheader("Discover scholarly literature")
    st.write(
        "Search OpenAlex for scholarly records. Discovery returns metadata and "
        "an abstract when indexed; it does not download a PDF or add a paper "
        "to the processed RAG corpus."
    )
    st.caption(
        "Optionally configure OPENALEX_MAILTO with a contact email for "
        "OpenAlex polite-pool identification."
    )
    topic = st.text_input(
        "Research topic",
        placeholder="e.g., evaluation of retrieval-augmented generation",
        key="discovery_topic",
    )
    st.button("New Search / Reset", key="reset_discovery", on_click=_reset_discovery)
    result_limit = st.slider(
        "Maximum results", min_value=1, max_value=20, value=10
    )
    if st.button("Search OpenAlex", key="search_openalex"):
        if not topic.strip():
            st.warning("Enter a research topic before searching.")
        else:
            try:
                from src.academic_search import (
                    rank_papers,
                    search_academic_papers,
                )

                with st.spinner("Searching OpenAlex..."):
                    found = search_academic_papers(topic, max_results=result_limit)
                    st.session_state["openalex_results"] = rank_papers(
                        found, final_results=result_limit
                    )
                    st.session_state["openalex_error"] = ""
            except (requests.RequestException, ValueError) as error:
                st.session_state["openalex_results"] = []
                st.session_state["openalex_error"] = str(error)

    if st.session_state.get("openalex_error"):
        st.error(
            "OpenAlex search failed. The existing local-corpus Q&A remains "
            f"available. Details: {st.session_state['openalex_error']}"
        )

    for number, paper in enumerate(
        st.session_state.get("openalex_results", []), start=1
    ):
        with st.expander(f"{number}. {paper['title']}", expanded=number == 1):
            st.write(f"**Authors:** {paper.get('authors') or 'Not provided'}")
            st.write(f"**Year:** {paper.get('year') or 'Not provided'}")
            st.write(f"**DOI:** {paper.get('doi') or 'Not provided'}")
            if paper.get("url"):
                st.markdown(f"[Scholarly record]({paper['url']})")
            if paper.get("abstract"):
                st.markdown("**OpenAlex-indexed abstract (not full text):**")
                st.write(paper["abstract"])
            else:
                st.info("OpenAlex did not provide an indexed abstract.")
            if paper.get("pdf_url"):
                st.markdown(f"[PDF source URL]({paper['pdf_url']})")
            else:
                st.write("No PDF URL was returned.")

            doi = str(paper.get("doi") or "").strip().casefold()
            verified_local_match = False
            if doi and pipeline is not None:
                for file_name, source in pipeline.ASSOCIATED_SOURCES.items():
                    rows = pipeline.chunks_df[
                        pipeline.chunks_df["file_name"].astype(str) == file_name
                    ]
                    if (
                        str(source.get("doi") or "").strip().casefold() == doi
                        and not rows.empty
                        and (rows["title"].astype(str) == str(source.get("title"))).all()
                    ):
                        verified_local_match = True
                        break
            if verified_local_match:
                st.success("A metadata-consistent copy is already downloaded and processed locally.")
            elif pipeline is None:
                st.caption(
                    "Local-corpus matching was not checked; this discovery "
                    "record has not been added to the current session corpus."
                )
            else:
                st.caption(
                    "Discovered metadata only; this result has not been "
                    "downloaded or verified in the local processed corpus."
                )

with draft_tab:
    st.subheader("Multi-question evidence collection")
    st.write(
        "Retrieve evidence for several aspects of one topic, then assemble a "
        "citation-linked outline. Excerpts are not rewritten into unsupported "
        "paper prose; missing sections and cross-paper interpretations are "
        "identified explicitly."
    )
    draft_topic = st.text_input(
        "Working research topic",
        placeholder="Retrieval-Augmented Generation",
        key="draft_topic",
    )
    draft_questions = st.text_area(
        "Research questions (one per line)",
        value=(
            "What is the topic and how is it defined?\n"
            "What methods and evaluation approaches are reported?\n"
            "What author-stated research gaps and challenges are reported?\n"
            "What future directions are proposed?"
        ),
        height=150,
        key="draft_questions",
    )
    st.button("New Outline / Reset", key="reset_gap_outline", on_click=_reset_gap_outline)
    if st.button("Retrieve evidence for outline", key="retrieve_draft_evidence"):
        if not draft_topic.strip():
            st.warning("Enter a working topic.")
        else:
            questions = [
                line.strip()
                for line in draft_questions.splitlines()
                if line.strip()
            ]
            collected = []
            errors = []
            with st.spinner("Collecting evidence across the local corpus..."):
                try:
                    pipeline = load_models()
                except Exception as error:
                    errors.append(f"Could not load the local corpus pipeline: {error}")
                else:
                    for question in questions:
                        try:
                            retrieval_question = (
                                f"{question} Research topic: {draft_topic.strip()}."
                            )
                            result = pipeline.answer_question(retrieval_question)
                        except Exception as error:
                            errors.append(f"{question}: {error}")
                        else:
                            collected.extend(result["evidence"])
            from src.paper_drafter import deduplicate_evidence
            st.session_state["draft_evidence"] = deduplicate_evidence(collected)
            st.session_state["draft_retrieval_errors"] = errors

    for error in st.session_state.get("draft_retrieval_errors", []):
        st.error(f"Evidence retrieval failed: {error}")

    draft_evidence = st.session_state.get("draft_evidence", [])
    if draft_evidence:
        st.success(
            f"Collected {len(draft_evidence)} evidence passages from "
            f"{len({item.get('paper_id') for item in draft_evidence})} paper IDs."
        )
        selected_indices = st.multiselect(
            "Evidence to include in the outline",
            options=list(range(len(draft_evidence))),
            default=list(range(len(draft_evidence))),
            format_func=lambda index: (
                f"{draft_evidence[index].get('paper_id', 'Unknown')} | "
                f"Page {draft_evidence[index].get('page', 'Unknown')} | "
                f"{draft_evidence[index].get('title', 'Untitled paper')}"
            ),
        )
        from src.paper_drafter import build_paper_draft

        draft = build_paper_draft(
            draft_topic,
            [draft_evidence[index] for index in selected_indices],
        )
        st.warning(
            "This is a partial evidence outline, not a complete research "
            "paper. Abstract, keywords, and any unsupported sections are "
            "left undrafted. Interpretive cross-paper gaps require researcher "
            "review and are not asserted as author-stated gaps."
        )
        st.markdown(f"# Working title: {draft['title']}")
        for heading, points in draft["sections"].items():
            st.markdown(f"### {heading}")
            if points:
                for point in points:
                    st.markdown(point)
            else:
                st.info(
                    "Not drafted: selected evidence does not directly support "
                    "this section."
                )
        st.markdown("### References from selected evidence")
        if draft["references"]:
            for reference in draft["references"]:
                st.markdown(f"- {reference}")
        else:
            st.info("No citation-bearing evidence was selected.")
        st.caption(
            f"{draft['evidence_count']} unique passages from "
            f"{draft['source_count']} source identifiers."
        )

        # Export the existing evidence-based outline without inventing content.
        outline_lines = [
            f"# {draft['title']}",
            "",
            "> Partial evidence-based outline, not a complete research paper.",
            "",
        ]
        for heading, points in draft["sections"].items():
            outline_lines.extend([f"## {heading}", ""])
            if points:
                outline_lines.extend(points)
            else:
                outline_lines.append(
                    "_Not drafted: selected evidence does not directly "
                    "support this section._"
                )
            outline_lines.append("")

        outline_lines.extend(["## References", ""])
        if draft["references"]:
            outline_lines.extend(
                f"- {reference}" for reference in draft["references"]
            )
        else:
            outline_lines.append("No citation-bearing evidence was selected.")

        outline_lines.extend([
            "",
            "## Draft status",
            "",
            f"- Unique evidence passages: {draft['evidence_count']}",
            f"- Source identifiers: {draft['source_count']}",
            "- Missing sections: "
            + (
                ", ".join(draft["missing_sections"])
                if draft["missing_sections"]
                else "None"
            ),
        ])
        outline_markdown = "\n".join(outline_lines)

        safe_name = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in draft["title"]
        ).strip("_") or "research_outline"

        st.download_button(
            label="Download Outline as Markdown",
            data=outline_markdown,
            file_name=f"{safe_name}_outline.md",
            mime="text/markdown",
            key="download_research_outline",
        )
    elif "draft_evidence" in st.session_state:
        st.info(
            "No usable evidence was retrieved. The outline is intentionally "
            "not drafted."
        )


with workbench_tab:
    st.subheader("Discover, retrieve, compare, and draft from selected papers")
    st.write(
        "Search OpenAlex and Crossref, select papers, retrieve accessible full "
        "text or indexed abstracts, and build evidence-linked comparisons. "
        "Selected PDFs are processed in memory and are not added to either "
        "existing corpus."
    )
    st.caption(
        "Full-text access depends on source availability and publisher "
        "restrictions. Abstract-only records are marked as such."
    )
    research_topic = st.text_input(
        "Research topic for the complete workflow",
        placeholder="e.g., retrieval-augmented generation evaluation",
        key="workbench_topic",
    )
    st.button("New Research / Reset", key="reset_workbench", on_click=_reset_workbench)
    search_limit = st.slider(
        "Records to retrieve across both sources",
        min_value=2,
        max_value=30,
        value=12,
        key="workbench_limit",
    )
    if st.button("Search OpenAlex and Crossref", key="workbench_search"):
        for key in (
            "workbench_results", "workbench_analysis", "workbench_search_errors",
            "workbench_availability", "workbench_claim_result", "workbench_crossref_checks",
            "workbench_citations",
        ):
            st.session_state.pop(key, None)
        st.session_state.pop("workbench_selected", None)
        st.session_state.pop("workbench_question", None)
        if not research_topic.strip():
            st.warning("Enter a research topic.")
        else:
            try:
                from src.academic_search import search_across_sources

                with st.spinner("Searching scholarly indexes..."):
                    records, source_errors = search_across_sources(
                        research_topic, max_results=search_limit
                    )
                st.session_state["workbench_results"] = records
                st.session_state["workbench_search_errors"] = source_errors
            except Exception as error:
                st.session_state["workbench_search_errors"] = [str(error)]
                st.session_state["workbench_results"] = []

    for error in st.session_state.get("workbench_search_errors", []):
        st.warning(f"Some scholarly search results may be unavailable: {error}")

    records = st.session_state.get("workbench_results", [])
    if records:
        labels = {
            f"{number}. {paper.get('title', 'Untitled')} | "
            f"{paper.get('source_database', 'source')} | "
            f"{paper.get('year') or 'year unknown'} | "
            f"{paper.get('doi') or 'DOI unavailable'}": paper
            for number, paper in enumerate(records, start=1)
        }
        selected_labels = st.multiselect(
            "Select papers to retrieve and analyze (up to 8)",
            options=list(labels),
            default=list(labels)[:min(5, len(labels))],
            key="workbench_selected",
        )
        if len(selected_labels) > 8:
            st.warning("Select at most 8 papers so full-text review remains manageable.")
            selected_labels = selected_labels[:8]
        analysis_question = st.text_input(
            "Research question for evidence retrieval",
            value=f"What do these papers report about {research_topic.strip()}?",
            key="workbench_question",
        )
        if st.button("Retrieve and analyze selected papers", key="workbench_analyze"):
            if not selected_labels:
                st.warning("Select at least one paper.")
            elif not research_topic.strip():
                st.warning("Enter a research topic.")
            else:
                from src.paper_drafter import build_research_paper_draft
                from src.research_workflow import (
                    build_research_corpus,
                    compare_papers,
                    identify_research_gaps,
                    paper_id_for_record,
                    retrieve_selected_evidence,
                    verify_answer_support,
                    verify_metadata_against_crossref,
                    verify_paper_metadata,
                )

                selected_papers = [labels[label] for label in selected_labels]
                st.session_state.pop("workbench_analysis", None)
                st.session_state.pop("workbench_availability", None)
                st.session_state.pop("workbench_claim_result", None)
                st.session_state.pop("workbench_citations", None)
                st.session_state.pop("workbench_crossref_checks", None)
                corpus = None
                try:
                    with st.spinner(
                        "Retrieving accessible content and loading local embedding/reranking models..."
                    ):
                        corpus = build_research_corpus(selected_papers)
                        if not corpus["chunks"]:
                            st.session_state["workbench_availability"] = corpus
                            raise ValueError(
                                "No selected record provided readable PDF text or an indexed abstract."
                            )
                        pipeline = load_models()
                        evidence = []
                        for paper in corpus["papers"]:
                            paper_chunks = [
                                item for item in corpus["chunks"]
                                if item["paper_id"] == paper_id_for_record(paper)
                            ]
                            evidence.extend(
                                retrieve_selected_evidence(
                                    analysis_question,
                                    paper_chunks,
                                    pipeline.embedding_model,
                                    pipeline.reranker,
                                    top_k=3,
                                )
                            )
                        answer_error = ""
                        if evidence:
                            try:
                                generated_answer = pipeline.generate_answer(
                                    analysis_question, evidence
                                )
                            except Exception as error:
                                from src.llm_generator import generate_evidence_summary

                                answer_error = str(error)
                                generated_answer = generate_evidence_summary(
                                    "The selected evidence supports these statements",
                                    evidence,
                                )
                        else:
                            generated_answer = (
                                "The retrieved academic evidence is insufficient "
                                "to answer this question reliably."
                            )
                        answer_support = verify_answer_support(
                            generated_answer, evidence
                        )
                        answer_grounded = (
                            answer_support["status"]
                            == "exact source text and citation matched"
                        )
                        comparison = compare_papers(corpus["papers"], corpus["chunks"])
                        gaps = identify_research_gaps(corpus["chunks"])
                        draft = build_research_paper_draft(
                            research_topic, comparison, gaps, corpus["papers"]
                        )
                        metadata_checks = verify_paper_metadata(corpus["papers"])
                    st.session_state["workbench_analysis"] = {
                        "topic": research_topic,
                        "question": analysis_question,
                        "answer": generated_answer,
                        "answer_grounded": answer_grounded,
                        "answer_support": answer_support,
                        "answer_error": answer_error,
                        "papers": corpus["papers"],
                        "chunks": corpus["chunks"],
                        "evidence": evidence,
                        "comparison": comparison,
                        "gaps": gaps,
                        "draft": draft,
                        "metadata_checks": metadata_checks,
                        "errors": corpus["errors"],
                    }
                except Exception as error:
                    if corpus is not None and not corpus.get("chunks"):
                        st.warning(
                            "None of the selected records supplied readable full text or an indexed abstract. "
                            "Search again for records with abstracts, or select a paper with an accessible open PDF."
                        )
                    else:
                        st.error(f"Selected-paper analysis failed: {error}")

    availability = st.session_state.get("workbench_availability")
    if availability and not availability.get("chunks"):
        status_rows = [
            {
                "Paper": paper.get("title", "Title unavailable"),
                "Source": paper.get("source_database", "Unknown"),
                "Evidence level": paper.get("content_status", "unavailable"),
                "Reason": paper.get("content_error") or next(
                    (message for message in availability.get("errors", [])
                     if str(paper.get("title", "")) in message),
                    "No abstract or accessible PDF was returned.",
                ),
            }
            for paper in availability.get("papers", [])
        ]
        if status_rows:
            st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

    analysis = st.session_state.get("workbench_analysis")
    if analysis:
        from src.research_workflow import evaluate_workflow, verify_claim_support

        for error in analysis["errors"]:
            st.warning(error)
        full_text_count = sum(
            paper.get("content_status") == "full_text_pdf"
            for paper in analysis["papers"]
        )
        abstract_count = sum(
            paper.get("content_status") == "indexed_abstract"
            for paper in analysis["papers"]
        )
        unavailable_count = sum(
            paper.get("content_status") == "unavailable"
            for paper in analysis["papers"]
        )
        st.success(
            f"Prepared {len(analysis['papers']) - unavailable_count} of {len(analysis['papers'])} selected records "
            f"into {len(analysis['chunks'])} evidence chunks "
            f"({full_text_count} full-text PDFs, {abstract_count} abstracts)."
        )
        if unavailable_count:
            st.info(f"{unavailable_count} selected record(s) could not be analyzed from available content.")
        st.dataframe(
            pd.DataFrame([
                {
                    "Paper": paper.get("title", "Title unavailable"),
                    "Evidence level": paper.get("content_status", "unavailable"),
                    "Reason": paper.get("content_error") or (
                        "No abstract or accessible PDF was returned."
                        if paper.get("content_status") == "unavailable"
                        else ""
                    ),
                }
                for paper in analysis["papers"]
            ]),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Evidence-grounded answer")
        if analysis["answer_error"]:
            st.warning(
                "Language-model generation was unavailable; the app displayed "
                f"a cited evidence extract instead. Details: {analysis['answer_error']}"
            )
        st.write(analysis["answer"])
        if analysis["answer_grounded"]:
            st.success("The generator's source-label and text-support screen passed.")
        elif analysis["answer_support"]["status"].startswith("citations resolve"):
            st.warning(
                "The cited sources resolve to retrieved evidence, but the "
                "answer is paraphrased and its semantic support remains uncertain."
            )
        else:
            st.warning(
                "The answer did not pass the existing support screen, or there "
                "was insufficient evidence. Review its cited passages before use."
            )
        st.caption(analysis["answer_support"]["reason"])

        with st.expander("Paper metadata and content checks", expanded=False):
            st.dataframe(
                pd.DataFrame(analysis["metadata_checks"]),
                width="stretch",
            )
            st.caption(
                "Metadata is checked for completeness and internal conflicts. "
                "A field match is not independent publisher verification."
            )
            if st.button(
                "Verify DOI records with Crossref",
                key="verify_crossref_metadata",
            ):
                with st.spinner("Checking DOI records with Crossref..."):
                    checks = verify_metadata_against_crossref(analysis["papers"])
                st.session_state["workbench_crossref_checks"] = checks
            if st.session_state.get("workbench_crossref_checks"):
                st.dataframe(
                    pd.DataFrame(st.session_state["workbench_crossref_checks"]),
                    width="stretch",
                )
                st.caption(
                    "Crossref metadata comparisons are a cross-check, not proof "
                    "that a PDF is the version of record."
                )

        st.subheader("Retrieved evidence")
        if analysis["evidence"]:
            for number, item in enumerate(analysis["evidence"], start=1):
                with st.expander(
                    f"{number}. {item['title']} | Page {item['page']} | {item['content_type']}",
                    expanded=number <= 3,
                ):
                    st.write(item["text"])
                    location = (
                        f"p. {item['page']}"
                        if str(item["page"]).isdigit()
                        else str(item["page"])
                    )
                    st.caption(
                        f"[{item['paper_id']}, {location}] "
                        f"Chunk: {item['chunk_id']} | DOI: {item.get('doi') or 'not supplied'}"
                    )
        else:
            st.warning("No evidence was retrieved for this query from the selected records.")

        single_paper = len(analysis["papers"]) == 1
        st.subheader("Structured single-paper analysis" if single_paper else "Structured paper comparison")
        st.caption(
            "Cells contain source sentences selected by transparent keyword "
            "rules. Empty cells mean no candidate sentence was found; they do "
            "not mean the paper lacks that feature."
        )
        fields = (
            "Objectives", "Methodology", "Models", "Datasets",
            "Evaluation metrics", "Findings", "Limitations",
        )
        comparison_table_rows = []
        for row in analysis["comparison"]:
            table_row = {
                "Paper ID": row["paper_id"],
                "Title": row["title"],
                "Content": row["content_type"],
            }
            for field in fields:
                table_row[field] = "\n\n".join(
                    f'{passage["quote"]} {passage["citation"]}'
                    for passage in row[field]
                ) or "No directly matching evidence sentence found."
            comparison_table_rows.append(table_row)
            with st.expander(row["title"], expanded=False):
                st.caption(f"{row['paper_id']} | content: {row['content_type']}")
                for field in fields:
                    st.markdown(f"**{field}**")
                    if row[field]:
                        for passage in row[field]:
                            st.markdown(f'> “{passage["quote"]}” {passage["citation"]}')
                    else:
                        st.caption("No directly matching evidence sentence found.")
        st.dataframe(
            pd.DataFrame(comparison_table_rows),
            width="stretch",
            hide_index=True,
        )
        comparison_rows = [
            {
                "paper_id": row["paper_id"],
                "title": row["title"],
                "field": field,
                "evidence_quote": passage["quote"],
                "citation": passage["citation"],
                "content_type": row["content_type"],
            }
            for row in analysis["comparison"]
            for field in fields
            for passage in row[field]
        ]
        comparison_csv = pd.DataFrame(comparison_rows).to_csv(index=False)
        from src.pdf_reports import comparison_report_pdf

        comparison_pdf = comparison_report_pdf(
            analysis["topic"], analysis["papers"], analysis["comparison"], analysis["gaps"],
            report_title="Structured Single-Paper Analysis" if single_paper else "Academic Paper Comparison",
        )
        st.download_button(
            "Download single-paper analysis (PDF)" if single_paper else "Download paper comparison report (PDF)",
            data=comparison_pdf,
            file_name="single_paper_analysis.pdf" if single_paper else "paper_comparison_report.pdf",
            mime="application/pdf",
            key="download_comparison_pdf",
        )
        st.download_button(
            "Download comparison evidence (CSV)",
            data=comparison_csv,
            file_name="paper_comparison_evidence.csv",
            mime="text/csv",
            key="download_comparison_csv",
        )

        st.subheader("Research gaps and opportunities")
        st.markdown("**Explicit gap statements in retrieved text**")
        if analysis["gaps"]["explicit_gaps"]:
            for gap in analysis["gaps"]["explicit_gaps"]:
                st.markdown(f'> “{gap["quote"]}” {gap["citation"]}')
        else:
            st.info("No explicit research-gap statement was identified by the phrase-based screen.")
        st.markdown("**Possible recurring opportunities (inferred)**")
        if analysis["gaps"]["inferred_opportunities"]:
            for opportunity in analysis["gaps"]["inferred_opportunities"]:
                st.markdown(
                    f"- **{opportunity['theme']}** — {opportunity['label']}. "
                    f"Supporting papers: {opportunity['citation']}"
                )
        else:
            st.info("No recurring challenge theme met the two-paper screen.")

        st.subheader("Claim and citation check")
        claim = st.text_area(
            "Claim to check against selected-paper content",
            placeholder="Paste one factual claim and select its cited source paper(s).",
            key="workbench_claim",
        )
        selected_ids = sorted({item["paper_id"] for item in analysis["chunks"]})
        cited_ids = st.multiselect(
            "Cited paper IDs",
            options=selected_ids,
            key="workbench_citations",
        )
        if st.button("Check claim support", key="verify_workbench_claim"):
            if claim.strip():
                st.session_state["workbench_claim_result"] = verify_claim_support(
                    claim, cited_ids, analysis["chunks"]
                )
            else:
                st.warning("Enter a claim to check.")
        claim_result = st.session_state.get("workbench_claim_result")
        if claim_result:
            st.write(f"**Status:** {claim_result['status']}")
            st.write(f"**Lexical overlap score:** {claim_result['score']:.3f}")
            st.caption(claim_result["reason"])
            st.caption(
                "This screen checks citation presence and word overlap; it does "
                "not prove semantic entailment. Inspect the cited passage manually."
            )

        st.subheader("Evidence-based research-paper draft")
        st.warning(
            "This is a structured working draft made from quoted source text. "
            "Unsupported sections are left empty; it is not a finished paper "
            "or a substitute for researcher synthesis."
        )
        draft = analysis["draft"]
        st.markdown(f"# {draft['title']}")
        for heading, points in draft["sections"].items():
            st.markdown(f"### {heading}")
            if points:
                for point in points:
                    st.markdown(point)
            else:
                st.caption("Not drafted: no directly supporting evidence was selected.")

        st.markdown("### References from discovered metadata")
        for reference in draft["references"]:
            st.markdown(f"- {reference}")
        markdown_lines = [f"# {draft['title']}", "", f"> {draft['draft_status']}", ""]
        for heading, points in draft["sections"].items():
            markdown_lines.extend([f"## {heading}", ""])
            markdown_lines.extend(
                points or ["_Not drafted: no directly supporting evidence was selected._"]
            )
            markdown_lines.append("")
        markdown_lines.extend(["## References", ""])
        markdown_lines.extend(f"- {reference}" for reference in draft["references"])
        st.download_button(
            "Download evidence-based draft (Markdown)",
            data="\n".join(markdown_lines),
            file_name="research_draft.md",
            mime="text/markdown",
            key="download_workbench_draft",
        )
        from src.pdf_reports import draft_report_pdf
        st.download_button(
            "Download evidence-based draft (PDF)",
            draft_report_pdf(draft),
            "research_draft.pdf",
            "application/pdf",
            key="download_workbench_draft_pdf",
        )

        claims = [
            {
                "text": passage["quote"],
                "cited_paper_ids": [passage["evidence"]["paper_id"]],
            }
            for row in analysis["comparison"]
            for field in fields
            for passage in row[field]
        ]
        metrics = evaluate_workflow(
            analysis["papers"], analysis["comparison"], analysis["gaps"],
            draft, claims, analysis["evidence"],
        )
        st.subheader("Run-level workflow coverage")
        metric_columns = st.columns(4)
        metric_columns[0].metric(
            "Selected papers with evidence", f"{metrics['selected_paper_coverage']:.0%}"
        )
        metric_columns[1].metric(
            "Comparison cells with quotes", f"{metrics['comparison_field_coverage']:.0%}"
        )
        metric_columns[2].metric(
            "Draft sections with evidence", f"{metrics['draft_section_completeness']:.0%}"
        )
        metric_columns[3].metric("Explicit gap statements", metrics["explicit_gap_count"])
        st.caption(metrics["interpretation"])
        st.metric(
            "Answer support screen",
            "Passed" if analysis["answer_grounded"] else "Review required",
        )
        eval_columns = st.columns(4)
        if metrics["claim_lexical_support"] is None:
            eval_columns[0].metric("Quote support screen", "N/A")
        else:
            eval_columns[0].metric(
                "Quote support screen", f"{metrics['claim_lexical_support']:.0%}"
            )
        if metrics["citation_correctness"] is None:
            eval_columns[1].metric("Citation ID checks", "N/A")
        else:
            eval_columns[1].metric(
                "Citation ID checks", f"{metrics['citation_correctness']:.0%}"
            )
        if metrics["gap_support_coverage"] is None:
            eval_columns[2].metric("Explicit gap support", "N/A")
        else:
            eval_columns[2].metric(
                "Explicit gap support", f"{metrics['gap_support_coverage']:.0%}"
            )
        eval_columns[3].metric("Retrieval relevance", "Needs labels")
        st.caption(metrics["retrieval_relevance_note"])


with upload_tab:
    st.subheader("Research with your uploaded PDFs")
    st.write("Upload papers, templates, guidelines, or reference PDFs. Files are processed in memory for this session and are not added to either project corpus.")
    upload_generation = st.session_state.setdefault("upload_generation", 0)
    uploader_key = "research_pdf_uploads" if upload_generation == 0 else f"research_pdf_uploads_{upload_generation}"
    uploads = st.file_uploader(
        "Choose one or more PDF documents", type=["pdf"], accept_multiple_files=True,
        key=uploader_key,
    )
    roles = {}
    if uploads:
        from src.uploaded_documents import ROLES, infer_role

        st.markdown("**Assign a role to each document**")
        for number, uploaded in enumerate(uploads, start=1):
            upload_key = f"{number}:{uploaded.name}"
            roles[upload_key] = st.selectbox(
                f"{number}. {uploaded.name}", options=ROLES, index=ROLES.index(infer_role(uploaded.name)),
                key=f"upload_role_{number}" if upload_generation == 0 else f"upload_role_{upload_generation}_{number}",
            )
        st.button("Clear Uploads", key="clear_upload_selection", on_click=_clear_upload_selection)
    st.button("New Uploaded-PDF Task / Reset", key="reset_upload_form", on_click=_reset_upload_form)
    upload_task = st.selectbox(
        "What should the assistant do?",
        ["Answer a question", "Compare uploaded research papers", "Identify research gaps", "Draft a conference paper", "Draft a dissertation", "Draft a project report", "Create a literature review", "Create a structured research draft"],
        key="upload_task",
    )
    upload_question = st.text_input(
        "Question or research topic", placeholder="e.g., What datasets and evaluation metrics are reported?",
        key="upload_question",
    )
    if uploads:
        from src.uploaded_documents import TEMPLATE_ROLES
        template_options = {
            f"{number}:{item.name}": f"{number}. {item.name}"
            for number, item in enumerate(uploads, start=1)
            if roles.get(f"{number}:{item.name}") in TEMPLATE_ROLES
        }
        template_key = st.selectbox("Formatting template (optional)", ["No template"] + list(template_options), format_func=lambda value: template_options.get(value, value), key="upload_template") if template_options else "No template"
    else:
        template_key = "No template"
    if st.button("Process uploaded documents", type="primary", key="process_uploaded_pdfs"):
        if not uploads:
            st.warning("Upload at least one PDF.")
        elif not upload_question.strip():
            st.warning("Enter a question or research topic.")
        else:
            st.session_state.pop("uploaded_analysis", None)
            st.session_state.pop("uploaded_processing_report", None)
            try:
                from src.uploaded_documents import process_uploaded_pdfs, draft_with_template
                from src.research_workflow import compare_papers, identify_research_gaps, retrieve_selected_evidence
                from src.paper_drafter import build_research_paper_draft
                from src.llm_generator import question_type, generate_answer, generate_evidence_summary

                with st.spinner("Extracting pages and analyzing selected research evidence..."):
                    processed = process_uploaded_pdfs(uploads, roles)
                    st.session_state["uploaded_processing_report"] = processed
                    research_docs = [doc for doc in processed["documents"] if doc["role"] == "Research paper" and doc["content_status"] == "text extracted"]
                    evidence_chunks = [item for item in processed["chunks"] if item.get("role") == "Research paper"]
                    template_doc = next((doc for doc in processed["documents"] if doc["upload_key"] == template_key and doc["role"] in TEMPLATE_ROLES), None)
                    headings = template_doc.get("template_headings", []) if template_doc else []
                    if not evidence_chunks:
                        raise ValueError("No readable research-paper evidence was found. Assign research papers the Research paper role; template/reference documents are excluded from evidence.")
                    pipeline = load_models()
                    evidence = retrieve_selected_evidence(upload_question, evidence_chunks, pipeline.embedding_model, pipeline.reranker, top_k=10)
                    try:
                        answer = generate_answer(upload_question, evidence) if evidence else "Insufficient supporting evidence was extracted from the uploaded research papers."
                    except Exception:
                        answer = generate_evidence_summary("Evidence extracted from uploaded research papers", evidence) if evidence else "Insufficient supporting evidence was extracted from the uploaded research papers."
                    comparison = compare_papers(research_docs, evidence_chunks)
                    gaps = identify_research_gaps(evidence_chunks)
                    topic = upload_question.strip()
                    draft = build_research_paper_draft(topic, comparison, gaps, research_docs)
                    if template_doc and headings:
                        draft = draft_with_template(topic, evidence_chunks, headings)
                    elif upload_task == "Draft a conference paper":
                        draft = draft_with_template(topic, evidence_chunks, ["Abstract", "Keywords", "Introduction", "Literature review", "Methodology", "Datasets and evaluation", "Research gaps", "Discussion", "Conclusion", "References"])
                    elif upload_task == "Draft a dissertation":
                        draft = draft_with_template(topic, evidence_chunks, ["Abstract", "Introduction", "Problem statement and objectives", "Literature review", "Methodology", "Datasets and evaluation", "Findings and discussion", "Limitations", "Research gaps", "Conclusion", "References"])
                    elif upload_task == "Draft a project report":
                        draft = draft_with_template(topic, evidence_chunks, ["Abstract", "Introduction", "Problem statement and objectives", "Literature review", "System design and methodology", "Implementation", "Results and discussion", "Limitations", "Conclusion", "References"])
                    elif upload_task == "Create a literature review":
                        draft = draft_with_template(topic, evidence_chunks, ["Introduction", "Literature review", "Comparative analysis", "Research gaps", "Conclusion", "References"])
                st.session_state["uploaded_analysis"] = {
                    "processed": processed, "papers": research_docs, "chunks": evidence_chunks,
                    "evidence": evidence, "answer": answer, "comparison": comparison,
                    "gaps": gaps, "draft": draft, "question_type": question_type(upload_question),
                    "template": template_doc, "headings": headings, "task": upload_task,
                }
            except Exception as error:
                st.error(f"Uploaded-document workflow failed: {error}")

    processing_report = st.session_state.get("uploaded_processing_report")
    if processing_report:
        for error in processing_report["errors"]:
            st.warning(error)
        st.subheader("Document processing status")
        st.dataframe(pd.DataFrame(processing_report["documents"]), width="stretch")

    uploaded_analysis = st.session_state.get("uploaded_analysis")
    if uploaded_analysis:
        if uploaded_analysis["template"]:
            if uploaded_analysis["headings"]:
                st.success("Template headings extracted and used in the draft order.")
            else:
                st.warning("No reliable headings were detected; the built-in evidence outline is shown. Visual page layout is not reproduced from PDF.")
            st.caption("Template text was treated as formatting guidance and excluded from research evidence.")
        st.subheader(f"Question category: {uploaded_analysis['question_type']}")
        st.markdown("### Evidence-grounded answer")
        st.write(uploaded_analysis["answer"])
        st.caption("Review the cited evidence below. Generated paraphrases require human semantic verification.")
        for index, item in enumerate(uploaded_analysis["evidence"], start=1):
            with st.expander(f"{index}. {item['title']} | page {item['page']}"):
                st.write(item["text"])
                st.caption(f"[{item['paper_id']}, p. {item['page']}] | {item['chunk_id']}")
        single_paper = len(uploaded_analysis["papers"]) == 1
        st.subheader("Structured single-paper analysis" if single_paper else "Multi-paper comparison")
        fields = ("Objectives", "Methodology", "Models", "Datasets", "Evaluation metrics", "Findings", "Limitations")
        uploaded_table_rows = []
        for row in uploaded_analysis["comparison"]:
            table_row = {"Paper ID": row["paper_id"], "Title": row["title"]}
            for field in fields:
                table_row[field] = "\n\n".join(
                    f'{quote["quote"]} {quote["citation"]}'
                    for quote in row[field]
                ) or "No directly matching evidence sentence found."
            uploaded_table_rows.append(table_row)
            with st.expander(row["title"]):
                for field in fields:
                    st.markdown(f"**{field}**")
                    if row[field]:
                        for quote in row[field]:
                            st.markdown(f"> “{quote['quote']}” {quote['citation']}")
                    else:
                        st.caption("Not found in accessible content.")
        st.dataframe(
            pd.DataFrame(uploaded_table_rows),
            width="stretch",
            hide_index=True,
        )
        from src.pdf_reports import comparison_report_pdf
        report_title = "Structured Single-Paper Analysis" if single_paper else "Academic Paper Comparison"
        uploaded_pdf = comparison_report_pdf(upload_question, uploaded_analysis["papers"], uploaded_analysis["comparison"], uploaded_analysis["gaps"], report_title=report_title)
        report_label = "Download single-paper analysis (PDF)" if single_paper else "Download comparison report (PDF)"
        report_name = "uploaded_single_paper_analysis.pdf" if single_paper else "uploaded_paper_comparison.pdf"
        st.download_button(report_label, uploaded_pdf, report_name, "application/pdf", key="upload_comparison_pdf")
        st.subheader("Research gaps")
        for gap in uploaded_analysis["gaps"]["explicit_gaps"]:
            st.markdown(f"> “{gap['quote']}” {gap['citation']} — explicit phrase detected; review context.")
        for opportunity in uploaded_analysis["gaps"]["inferred_opportunities"]:
            st.markdown(f"- **Inferred opportunity: {opportunity['theme']}** — {opportunity['label']}. {opportunity['citation']}")
        st.subheader("Evidence-based draft")
        st.caption(uploaded_analysis["draft"].get("draft_status", "Quoted evidence only; unsupported sections remain empty."))
        draft_lines = [f"# {uploaded_analysis['draft']['title']}", ""]
        for heading, points in uploaded_analysis["draft"]["sections"].items():
            st.markdown(f"### {heading}")
            draft_lines.extend([f"## {heading}", ""])
            if points:
                for point in points:
                    st.markdown(point)
                draft_lines.extend(points)
            else:
                st.info("Not drafted: no direct supporting evidence was found.")
                draft_lines.append("_Not drafted: no direct supporting evidence was found._")
            draft_lines.append("")
        st.download_button("Download draft (Markdown)", "\n".join(draft_lines), "uploaded_research_draft.md", "text/markdown", key="upload_draft_md")
        from src.pdf_reports import draft_report_pdf
        st.download_button("Download draft (PDF)", draft_report_pdf(uploaded_analysis["draft"]), "uploaded_research_draft.pdf", "application/pdf", key="upload_draft_pdf")
