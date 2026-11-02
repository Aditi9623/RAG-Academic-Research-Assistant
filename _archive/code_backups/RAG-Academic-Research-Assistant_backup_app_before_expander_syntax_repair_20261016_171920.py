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

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666;
        margin-bottom: 25px;
    }

    .evidence-box {
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #ddd;
        margin-bottom: 12px;
    }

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


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📚 RAG-Based Academic Research Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Evidence-grounded research assistance using Retrieval-Augmented Generation'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ System Information")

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


# --------------------------------------------------
# Load System
# --------------------------------------------------

with st.spinner("Loading research assistant..."):

    try:
        pipeline = load_models()

    except Exception as e:

        st.error("System could not be loaded.")

        st.exception(e)

        st.stop()


ask_tab, discovery_tab, draft_tab = st.tabs(
    ["Research Q&A", "Scholarly discovery", "Gap synthesis & paper outline"]
)

with ask_tab:
    st.subheader("🔎 Ask a Research Question")
    query = st.text_area(
        "Enter your academic research question:",
        placeholder="Example: What is Retrieval-Augmented Generation?",
        height=100,
    )

    if st.button(
        "🚀 Generate Research Answer",
        type="primary",
        use_container_width=True,
        key="generate_research_answer",
    ):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            start_time = time.time()
            try:
                with st.spinner("🤖 Retrieving evidence and preparing an answer..."):
                    result = pipeline.answer_question(query)
            except Exception as error:
                st.error(f"The research question could not be answered: {error}")
            else:
                evidence = result["evidence"]
                st.divider()
                st.subheader("💡 Grounded Research Answer")
                st.caption(result.get("answer_origin", "Answer provenance unavailable"))
                st.write(result["answer"])
                st.subheader("📑 Evidence & Citations")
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

                elapsed_time = time.time() - start_time
                st.subheader("📊 Retrieval Statistics")
                col1, col2, col3 = st.columns(3)
                col1.metric("Corpus Chunks", pipeline.index.ntotal)
                col2.metric("Evidence Selected", len(evidence))
                col3.metric("Response Time", f"{elapsed_time:.2f} sec")
                st.subheader("🔄 RAG Pipeline")
                st.info(
                    "Research Question → Semantic Retrieval → Reranking → "
                    "Evidence Selection → Grounded Answer"
                )

with discovery_tab:
    st.subheader("🔍 Discover scholarly literature")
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
            if doi:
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
            else:
                st.caption(
                    "Discovered metadata only; this result has not been "
                    "downloaded or verified in the local processed corpus."
                )

with draft_tab:
    st.subheader("🧩 Multi-question evidence collection")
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
                for question in questions:
                    try:
                        result = pipeline.answer_question(question)
                    except Exception as error:
                        errors.append(f"{question}: {error}")
                    else:
                        collected.extend(result["evidence"])
            st.session_state["draft_evidence"] = collected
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