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
        --research-navy: #0f172a;
        --research-teal: #0f766e;
        --research-paper: #f8fafc;
        --research-panel: #f1f5f9;
        --research-card: #ffffff;
        --research-ink: #0f172a;
        --research-muted: #475569;
        --research-border: #cbd5e1;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp { background: var(--research-paper); color: var(--research-ink); }
    .block-container { padding: 3.75rem 2.4rem 2.5rem; max-width: 1500px; }
    [data-testid="stHeader"] { background: var(--research-paper); border-bottom: 1px solid #e2e8f0; }
    .main-title { font-size: 2.05rem; line-height: 1.2; font-weight: 700; color: var(--research-navy); letter-spacing: -.025em; margin: 0 0 .35rem; }
    .subtitle { font-size: 1rem; line-height: 1.5; color: var(--research-muted); margin-bottom: 1.35rem; max-width: 760px; }
    h1, h2, h3, h4 { color: var(--research-navy); letter-spacing: -.012em; }
    h2 { padding-top: .15rem; }
    p, label { line-height: 1.55; }
    [data-testid="stCaptionContainer"], small { color: var(--research-muted) !important; }

    /* Tabs: teal active text & underline, no red highlight bleed */
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--research-border); }
    [data-testid="stTabs"] button[data-baseweb="tab"] { padding: .6rem .9rem; border-left: none !important; border-right: none !important; border-top: none !important; }
    [data-testid="stTabs"] button[data-baseweb="tab"],
    [data-testid="stTabs"] button[data-baseweb="tab"] p { color: var(--research-muted); font-weight: 560; margin: 0; }
    [data-testid="stTabs"] button[aria-selected="true"],
    [data-testid="stTabs"] button[aria-selected="true"] p,
    [data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] {
        color: var(--research-teal) !important;
        font-weight: 650 !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] { border-bottom: 2px solid var(--research-teal) !important; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: var(--research-teal) !important; }
    [data-testid="stTabs"] [data-baseweb="tab-border"] { background-color: var(--research-border) !important; }

    /* Buttons: keep crisp white text on primary teal button */
    div.stButton > button, div.stDownloadButton > button {
        border-radius: .45rem; border: 1px solid var(--research-border);
        color: var(--research-navy); background: #ffffff;
        font-weight: 600; min-height: 2.5rem;
        transition: background-color .12s ease, border-color .12s ease;
    }
    div.stButton > button p, div.stDownloadButton > button p { color: inherit !important; margin: 0; }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: var(--research-teal); color: var(--research-teal) !important; background: #f0fdfa;
    }
    div.stButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background-color: #0f766e !important; border-color: #0f766e !important; color: #ffffff !important;
    }
    div.stButton > button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"] * {
        color: #ffffff !important;
    }
    div.stButton > button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background-color: #0d665f !important; border-color: #0d665f !important; color: #ffffff !important;
    }
    div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible,
    input:focus-visible, textarea:focus-visible { outline: 2px solid #0f766e; outline-offset: 2px; }

    /* Cards, inputs, alerts */
    [data-testid="stMetric"] { background: var(--research-card); padding: .7rem .9rem; border: 1px solid #e2e8f0; border-radius: .55rem; box-shadow: 0 1px 2px rgba(15,23,42,.05); }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: var(--research-ink); }
    [data-testid="stExpander"] { background: var(--research-card); border: 1px solid #e2e8f0; border-radius: .55rem; }
    [data-testid="stDataFrame"] { width: 100%; border: 1px solid #e2e8f0; border-radius: .45rem; overflow-x: auto; background: #ffffff; }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div {
        border-radius: .45rem; background-color: #ffffff; color: var(--research-ink); border-color: var(--research-border);
    }
    [data-testid="stAlert"] { border-radius: .5rem; }
    [data-testid="stFileUploader"] { background: #ffffff; border: 1px dashed #94a3b8; border-radius: .6rem; padding: .45rem; }
    .evidence-box { padding: 1rem; border-radius: .55rem; border: 1px solid #e2e8f0; background: var(--research-card); margin-bottom: .75rem; }

    /* Compact sidebar so Document Chunks (616) and Papers (10) fit without clipping */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: #f1f5f9; border-right: 1px solid #e2e8f0; }
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1.1rem 1.1rem 1rem; }
    [data-testid="stSidebar"] hr { margin: .65rem 0; }
    [data-testid="stSidebar"] p { margin-bottom: .25rem; line-height: 1.35; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 1rem; margin: .2rem 0 .45rem; color: var(--research-navy); }
    [data-testid="stSidebar"] [data-testid="stMetric"] { padding: .45rem .7rem; box-shadow: none; }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1.5rem; }

    @media (max-width: 900px) { .block-container { padding: 3.5rem 1.3rem 2.5rem; } }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .8rem 2rem; }
        .main-title { font-size: 1.65rem; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0; }
        [data-testid="stTabs"] button[data-baseweb="tab"] { padding: .55rem .5rem; font-size: .88rem; }
    }
    
    /* === Dark Theme Upgrade (in-place UX polish) === */
    :root {
        --research-paper: #0b1120;
        --research-card: #131c31;
        --research-ink: #e2e8f0;
        --research-muted: #94a3b8;
        --research-navy: #f1f5f9;
        --research-teal: #2dd4bf;
        --research-border: #24324a;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: #0b1120 !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.92) !important;
        border-bottom: 1px solid #1e293b !important;
        backdrop-filter: blur(8px);
    }
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
        background: #0f172a !important;
        border-right: 1px solid #1e293b !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] * { color: #cbd5e1; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong { color: #f8fafc !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 0.15rem;
    }
    [data-testid="stTabs"] [data-baseweb="tab"] {
        color: #94a3b8 !important;
        background: transparent !important;
        border-radius: 0.45rem 0.45rem 0 0;
        padding: 0.5rem 0.85rem;
        font-weight: 500;
    }
    [data-testid="stTabs"] [aria-selected="true"] {
        color: #2dd4bf !important;
        background: rgba(20, 184, 166, 0.10) !important;
        font-weight: 600;
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: #14b8a6 !important;
        height: 2.5px !important;
    }
    [data-testid="stTabs"] [data-baseweb="tab-border"] {
        background-color: #1e293b !important;
    }
    div.stButton > button,
    div.stDownloadButton > button {
        color: #e2e8f0 !important;
        background: #131c31 !important;
        border: 1px solid #2d3f5e !important;
        border-radius: 0.5rem !important;
        transition: background-color .15s ease, border-color .15s ease;
    }
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        border-color: #14b8a6 !important;
        color: #2dd4bf !important;
        background: #16243d !important;
    }
    div.stButton > button[kind="primary"] {
        background: #0f766e !important;
        border-color: #14b8a6 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #0d9488 !important;
        border-color: #2dd4bf !important;
        color: #ffffff !important;
    }
    [data-testid="stMetric"] {
        background: #131c31 !important;
        border: 1px solid #24324a !important;
        border-radius: 0.65rem !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 4px 14px rgba(2, 6, 23, 0.35) !important;
    }
    [data-testid="stMetricLabel"] * { color: #94a3b8 !important; }
    [data-testid="stMetricValue"] * { color: #f8fafc !important; }
    [data-testid="stExpander"] {
        background: #131c31 !important;
        border: 1px solid #24324a !important;
        border-radius: 0.65rem !important;
    }
    [data-testid="stExpander"] summary { color: #e2e8f0 !important; }
    [data-testid="stDataFrame"] {
        background: #131c31 !important;
        border: 1px solid #24324a !important;
        border-radius: 0.6rem !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-baseweb="select"] > div,
    [data-baseweb="input"] {
        background-color: #131c31 !important;
        color: #e2e8f0 !important;
        border-color: #2d3f5e !important;
        border-radius: 0.5rem !important;
    }
    [data-baseweb="tag"] {
        background-color: #0f766e !important;
        color: #f8fafc !important;
    }
    [data-testid="stFileUploader"] {
        background: #131c31 !important;
        border: 1px dashed #38bdf8 !important;
        border-radius: 0.65rem !important;
        padding: 0.55rem !important;
    }
    [data-testid="stFileUploader"] section {
        background: #0f172a !important;
    }
    .evidence-box {
        background: #131c31 !important;
        border: 1px solid #24324a !important;
        border-radius: 0.65rem !important;
        color: #e2e8f0 !important;
    }
    .lit-hero-bar {
        background: linear-gradient(135deg, #131c31 0%, #16243d 100%);
        border: 1px solid #24324a;
        border-left: 4px solid #14b8a6;
        border-radius: 0.65rem;
        padding: 0.85rem 1.1rem;
        margin: 0.4rem 0 0.8rem 0;
        color: #e2e8f0;
    }
    .lit-hero-bar .lit-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .lit-hero-bar .lit-sub {
        font-size: 0.84rem;
        color: #94a3b8;
    }
    .gap-card {
        background: #131c31;
        border: 1px solid #24324a;
        border-left: 3.5px solid #14b8a6;
        border-radius: 0.6rem;
        padding: 0.78rem 1rem;
        margin-bottom: 0.65rem;
        color: #e2e8f0;
    }
    .gap-card.gap-reporting { border-left-color: #f59e0b; }
    .gap-card.gap-explicit { border-left-color: #38bdf8; }
    .gap-card-head {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
        margin-bottom: 0.35rem;
    }
    .gap-card-title {
        font-weight: 600;
        color: #f8fafc;
        font-size: 0.94rem;
    }
    .gap-pill {
        font-size: 0.74rem;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        background: rgba(20, 184, 166, 0.16);
        color: #5eead4;
        border: 1px solid rgba(45, 212, 191, 0.35);
    }
    .gap-pill.amber {
        background: rgba(245, 158, 11, 0.14);
        color: #fcd34d;
        border-color: rgba(245, 158, 11, 0.35);
    }
    .gap-pill.sky {
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border-color: rgba(56, 189, 248, 0.35);
    }
    .gap-card-body {
        font-size: 0.87rem;
        color: #cbd5e1;
        line-height: 1.48;
    }
    .gap-card-cite {
        margin-top: 0.32rem;
        font-size: 0.78rem;
        color: #94a3b8;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    h1, h2, h3, h4 { color: #f8fafc !important; }
    p, li, label, .stMarkdown { color: #e2e8f0; }
    .stCaption, [data-testid="stCaptionContainer"] * { color: #94a3b8 !important; }
    hr { border-color: #1e293b !important; }
    
    /* === Final Polish: Wrapped Dark Literature Table & Chat UI === */
    .lit-table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid #24324a;
        border-radius: 0.7rem;
        background: #0f172a;
        box-shadow: 0 6px 20px rgba(2, 6, 23, 0.38);
        margin: 0.35rem 0 0.85rem 0;
    }
    table.lit-summary-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
        line-height: 1.45;
        color: #e2e8f0;
        table-layout: auto;
    }
    table.lit-summary-table thead th {
        background: #16243d;
        color: #5eead4;
        font-weight: 600;
        text-align: left;
        padding: 0.65rem 0.75rem;
        border-bottom: 1.5px solid #14b8a6;
        white-space: nowrap;
        font-size: 0.81rem;
        letter-spacing: 0.01em;
    }
    table.lit-summary-table tbody td {
        padding: 0.68rem 0.75rem;
        border-bottom: 1px solid #1e293b;
        vertical-align: top;
        color: #e2e8f0;
        word-break: break-word;
        min-width: 115px;
    }
    table.lit-summary-table tbody td.col-authors { min-width: 125px; font-weight: 600; color: #f8fafc; }
    table.lit-summary-table tbody td.col-theme { min-width: 165px; color: #f1f5f9; }
    table.lit-summary-table tbody td.col-method { min-width: 175px; }
    table.lit-summary-table tbody td.col-finding { min-width: 175px; }
    table.lit-summary-table tbody td.col-source { min-width: 95px; white-space: nowrap; }
    table.lit-summary-table tbody tr:nth-child(even) { background: rgba(19, 28, 49, 0.55); }
    table.lit-summary-table tbody tr:hover { background: rgba(20, 184, 166, 0.08); }
    table.lit-summary-table tbody tr:last-child td { border-bottom: none; }
    .src-badge {
        display: inline-block;
        padding: 0.16rem 0.48rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 500;
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.32);
    }
    .src-badge.pdf {
        background: rgba(20, 184, 166, 0.16);
        color: #5eead4;
        border-color: rgba(45, 212, 191, 0.38);
    }
    .src-badge.na {
        background: rgba(148, 163, 184, 0.12);
        color: #94a3b8;
        border-color: rgba(148, 163, 184, 0.28);
    }
    .muted-cell { color: #64748b; font-style: italic; }
    .qa-welcome {
        background: linear-gradient(135deg, #131c31 0%, #16243d 100%);
        border: 1px solid #24324a;
        border-radius: 0.8rem;
        padding: 1.25rem 1.4rem;
        margin: 0.4rem 0 0.9rem 0;
        text-align: center;
    }
    .qa-welcome-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 0.3rem;
    }
    .qa-welcome-sub {
        font-size: 0.87rem;
        color: #94a3b8;
    }
    [data-testid="stChatMessage"] {
        background: #131c31 !important;
        border: 1px solid #24324a !important;
        border-radius: 0.7rem !important;
        padding: 0.75rem 0.95rem !important;
        margin-bottom: 0.65rem !important;
    }
    .qa-meta-bar {
        font-size: 0.77rem;
        color: #94a3b8;
        margin-top: 0.35rem;
        padding-top: 0.3rem;
        border-top: 1px solid #1e293b;
    }
    
    /* === 5-Tab UX Polish CSS === */
    .tab-banner { display:flex; flex-wrap:wrap; align-items:center; gap:0.55rem 0.85rem; background:linear-gradient(90deg,#131c31 0%,#0f172a 100%); border:1px solid #24324a; border-left:3.5px solid #14b8a6; border-radius:0.6rem; padding:0.6rem 0.9rem; margin:0.25rem 0 0.85rem 0; font-size:0.85rem; line-height:1.4; color:#cbd5e1; }
    .tab-banner.sky { border-left-color:#38bdf8; }
    .tab-banner.amber { border-left-color:#f59e0b; }
    .tab-banner.violet { border-left-color:#a78bfa; }
    .tb-badge { display:inline-block; padding:0.16rem 0.58rem; border-radius:999px; font-size:0.72rem; font-weight:600; letter-spacing:0.02em; white-space:nowrap; background:rgba(20,184,166,0.15); color:#5eead4; border:1px solid rgba(45,212,191,0.36); }
    .tb-badge.sky { background:rgba(56,189,248,0.14); color:#7dd3fc; border-color:rgba(56,189,248,0.34); }
    .tb-badge.amber { background:rgba(245,158,11,0.14); color:#fcd34d; border-color:rgba(245,158,11,0.34); }
    .tb-badge.violet { background:rgba(167,139,250,0.14); color:#c4b5fd; border-color:rgba(167,139,250,0.34); }
    .tb-text strong { color:#f8fafc; font-weight:600; }
    .sb-status-row { display:flex; justify-content:space-between; align-items:center; gap:0.4rem; font-size:0.8rem; padding:0.3rem 0.45rem; margin-bottom:0.28rem; border-radius:0.45rem; background:rgba(15,23,42,0.75); border:1px solid #1e293b; color:#e2e8f0; }
    .sb-status-val { font-size:0.72rem; font-weight:600; color:#5eead4; white-space:nowrap; }
    .sb-status-val.off { color:#64748b; font-weight:500; }
    .sb-guide { background:rgba(15,23,42,0.65); border:1px solid #24324a; border-radius:0.55rem; padding:0.55rem 0.7rem; font-size:0.78rem; line-height:1.5; color:#cbd5e1; }
    .sb-guide-item { margin-bottom:0.32rem; padding-bottom:0.28rem; border-bottom:1px solid rgba(30,41,59,0.9); }
    .sb-guide-item:last-child { margin-bottom:0; padding-bottom:0; border-bottom:none; }
    .sb-guide-item b { color:#f8fafc; }
    .sb-guide-src { color:#7dd3fc; font-size:0.71rem; }
    .qa-active-strip { font-size:0.8rem; color:#cbd5e1; background:rgba(19,28,49,0.72); border:1px solid #24324a; border-radius:0.45rem; padding:0.38rem 0.7rem; margin:0.1rem 0 0.65rem 0; }
    .qa-active-strip b { color:#5eead4; }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH = os.path.join(BASE_DIR, "dataset", "processed", "chunks.csv")
METADATA_PATH = os.path.join(BASE_DIR, "dataset", "processed", "papers_metadata.csv")


@st.cache_data
def _load_corpus_summary(chunks_path, metadata_path, chunks_mtime, metadata_mtime):
    from src.citation_validator import normalize_doi
    chunks_df = pd.read_csv(chunks_path)
    paper_ids = set(chunks_df["paper_id"].astype(str).str.strip()) if "paper_id" in chunks_df.columns else set()
    active_dois = set()
    if "doi" in chunks_df.columns:
        for val in chunks_df["doi"].dropna().astype(str):
            nd = normalize_doi(val)
            if nd:
                active_dois.add(nd)
    if os.path.isfile(metadata_path):
        meta_df = pd.read_csv(metadata_path)
        if {"paper_number", "doi"}.issubset(meta_df.columns):
            for _, row in meta_df.iterrows():
                num = pd.to_numeric(row.get("paper_number"), errors="coerce")
                if pd.notna(num) and f"P{int(num):03d}" in paper_ids:
                    nd = normalize_doi(row.get("doi", ""))
                    if nd:
                        active_dois.add(nd)
    return len(chunks_df), len(paper_ids), sorted(active_dois)


def _get_corpus_summary():
    c_mt = os.path.getmtime(CHUNKS_PATH) if os.path.isfile(CHUNKS_PATH) else 0.0
    m_mt = os.path.getmtime(METADATA_PATH) if os.path.isfile(METADATA_PATH) else 0.0
    return _load_corpus_summary(CHUNKS_PATH, METADATA_PATH, c_mt, m_mt)


@st.cache_data
def _load_validator_tables(chunks_path, metadata_path, chunks_mtime, metadata_mtime):
    cat_df = pd.read_csv(metadata_path, dtype=str, keep_default_na=False) if os.path.isfile(metadata_path) else None
    chk_df = pd.read_csv(chunks_path, dtype=str, keep_default_na=False) if os.path.isfile(chunks_path) else None
    return cat_df, chk_df


def _get_validator_tables():
    c_mt = os.path.getmtime(CHUNKS_PATH) if os.path.isfile(CHUNKS_PATH) else 0.0
    m_mt = os.path.getmtime(METADATA_PATH) if os.path.isfile(METADATA_PATH) else 0.0
    return _load_validator_tables(CHUNKS_PATH, METADATA_PATH, c_mt, m_mt)


# --------------------------------------------------
# Load Models
# --------------------------------------------------

@st.cache_resource
def load_models():
    from src import rag_pipeline

    # The pipeline module keeps corpus/index metadata available at import,
    # while deferring model weights. Initialize them here for tabs that call
    # embedding and reranking methods directly.
    initialize = getattr(rag_pipeline, "ensure_resources_loaded", None)
    if callable(initialize):
        initialize()
    return rag_pipeline


def _clear_question():
    st.session_state["research_question"] = ""


def _set_question_suggestion(question):
    st.session_state["research_question"] = question


def _reset_discovery():
    st.session_state["discovery_topic"] = ""
    st.session_state.pop("openalex_results", None)
    st.session_state.pop("openalex_error", None)
    st.session_state.pop("discovery_source_errors", None)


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

# === 5-Tab UX Helpers & Sidebar ===
import html as _ux_html

def _render_tab_banner(badge_text, purpose_text, tone="teal"):
    _cls = "" if tone == "teal" else f" {tone}"
    st.markdown(f'<div class="tab-banner{_cls}"><span class="tb-badge{_cls}">{_ux_html.escape(badge_text)}</span><span class="tb-text">{purpose_text}</span></div>', unsafe_allow_html=True)

def _get_session_source_counts(state_key):
    data = st.session_state.get(state_key)
    if not isinstance(data, dict):
        return 0, 0
    return len(data.get("papers") or []), len(data.get("chunks") or [])

def _normalize_qa_evidence(items):
    normalized = []
    for idx, raw in enumerate(items or [], start=1):
        if isinstance(raw, dict):
            item = dict(raw)
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            pid = str(item.get("paper_id") or "Unknown").strip()
            p_raw = item.get("page", item.get("page_number", ""))
            ct = str(item.get("content_status") or item.get("content_type") or "").strip().lower()
            p_str = "" if p_raw is None else str(p_raw).strip()
            page = "abstract" if (p_str == "0" and ct in ("abstract_only", "indexed_abstract")) else (p_str or "Unknown")
            a_raw = item.get("authors")
            authors = (", ".join(str(a).strip() for a in a_raw if str(a or "").strip()) if isinstance(a_raw, (list, tuple)) else str(a_raw or "").strip()) or "Not provided"
            item.update({"text": text, "paper_id": pid, "page": page, "chunk_id": str(item.get("chunk_id") or f"{pid}_C{idx}").strip(), "title": str(item.get("title") or "Untitled paper").strip(), "authors": authors, "year": str(item.get("year") or "N/A").strip(), "doi": str(item.get("doi") or "").strip(), "paper_url": str(item.get("paper_url") or item.get("url") or "").strip()})
            item.setdefault("page_number", page)
            normalized.append(item)
        elif str(raw or "").strip():
            normalized.append({"text": str(raw).strip(), "paper_id": "Unknown", "page": "Unknown", "page_number": "Unknown", "chunk_id": f"EXCERPT_{idx}", "title": "Retrieved passage", "authors": "Not provided", "year": "N/A", "doi": "", "paper_url": ""})
    return normalized

chunk_count, paper_count, _corpus_load_ok = 0, 0, False
try:
    chunk_count, paper_count, _ = _get_corpus_summary()
    _corpus_load_ok = True
except Exception:
    pass

_sel_papers_n, _sel_chunks_n = _get_session_source_counts("workbench_analysis")
_up_papers_n, _up_chunks_n = _get_session_source_counts("uploaded_analysis")

with st.sidebar:
    st.markdown("### Academic Research Assistant")
    st.caption("5-module local research workspace")
    st.divider()
    st.markdown("**Active Data Sources**")
    if _corpus_load_ok:
        _c_m1, _c_m2 = st.columns(2)
        _c_m1.metric("Document Chunks", chunk_count)
        _c_m2.metric("Papers", paper_count)
    else:
        st.warning("Dataset could not be loaded.")
    _loc_badge = f'<span class="sb-status-val">{paper_count}p &bull; {chunk_count}c</span>' if _corpus_load_ok else '<span class="sb-status-val off">Unavailable</span>'
    _sel_badge = f'<span class="sb-status-val">{_sel_papers_n}p &bull; {_sel_chunks_n}c</span>' if _sel_chunks_n else '<span class="sb-status-val off">Not run yet</span>'
    _up_badge = f'<span class="sb-status-val">{_up_papers_n}p &bull; {_up_chunks_n}c</span>' if _up_chunks_n else '<span class="sb-status-val off">Not run yet</span>'
    st.markdown(f'<div class="sb-status-row"><span>Local Corpus</span>{_loc_badge}</div><div class="sb-status-row"><span>Selected Papers</span>{_sel_badge}</div><div class="sb-status-row"><span>Uploaded PDFs</span>{_up_badge}</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown("**Which tab should I use?**")
    st.markdown('<div class="sb-guide"><div class="sb-guide-item"><b>1. Research Q&amp;A</b> &mdash; Chat or cited answers<br><span class="sb-guide-src">Source: General AI / Local / Selected / Uploaded</span></div><div class="sb-guide-item"><b>2. Scholarly discovery</b> &mdash; Search &amp; shortlist online<br><span class="sb-guide-src">Source: OpenAlex + Crossref (live)</span></div><div class="sb-guide-item"><b>3. Gap synthesis &amp; paper outline</b> &mdash; Gaps &amp; outline<br><span class="sb-guide-src">Source: Pre-indexed Local Corpus</span></div><div class="sb-guide-item"><b>4. Multi-paper research</b> &mdash; Table, gaps &amp; draft<br><span class="sb-guide-src">Source: Selected online papers (in-memory)</span></div><div class="sb-guide-item"><b>5. Uploaded PDFs</b> &mdash; Analyze your own files<br><span class="sb-guide-src">Source: Uploaded PDFs (session only)</span></div></div>', unsafe_allow_html=True)
    st.write("")
    with st.expander("System Information", expanded=False):
        st.write("**Embedding Model:** all-MiniLM-L6-v2")
        st.write("**Vector Database:** FAISS")
        st.write("**Reranker:** MS MARCO MiniLM")
        st.write("**LLM:** Qwen2.5-0.5B-Instruct")

pipeline = None


ask_tab, discovery_tab, draft_tab, workbench_tab, upload_tab = st.tabs(
    ["Research Q&A", "Scholarly discovery", "Gap synthesis & paper outline", "Multi-paper research", "Uploaded PDFs"]
)

with ask_tab:
    import html as _qa_html
    if "qa_chat_history" not in st.session_state:
        st.session_state["qa_chat_history"] = []
    def _clear_qa_chat():
        st.session_state["qa_chat_history"] = []

    _render_tab_banner("All Sources + General AI", "<strong>Use when:</strong> you want to ask questions, chat naturally, or get cited answers from the Local Corpus, Selected Papers, or Uploaded PDFs.", tone="teal")
    _qh1, _qh2 = st.columns([5, 1])
    _qh1.subheader("Research Q&A Chat")
    _qh2.button("New Chat", key="clear_qa_chat_history", on_click=_clear_qa_chat, width="stretch")

    _src_label_map = {
        "local": f"Local Corpus ({paper_count} papers, {chunk_count} chunks)" if _corpus_load_ok else "Local Corpus (pre-indexed)",
        "selected": f"Selected Papers ({_sel_papers_n} papers, {_sel_chunks_n} chunks)" if _sel_chunks_n else "Selected Papers (run Multi-paper research first)",
        "uploaded": f"Uploaded PDFs ({_up_papers_n} papers, {_up_chunks_n} chunks)" if _up_chunks_n else "Uploaded PDFs (run Uploaded PDFs first)",
        "none": "None (General AI Chat only)",
    }
    _src_short_map = {"local": "Local Corpus", "selected": "Selected Papers", "uploaded": "Uploaded PDFs", "none": "General AI"}
    _mc1, _mc2 = st.columns([3, 3])
    _qa_mode = _mc1.radio("Answer style", ["Research Mode (Strict Citations)", "Chatbot Mode (Natural Q&A)"], horizontal=True, key="qa_chat_mode")
    _is_chatbot = _qa_mode.startswith("Chatbot Mode")
    _src_options = ["local", "selected", "uploaded", "none"] if _is_chatbot else ["local", "selected", "uploaded"]
    if st.session_state.get("qa_knowledge_source") not in _src_options:
        st.session_state["qa_knowledge_source"] = "local"
    _src_key = _mc2.selectbox("Knowledge source", options=_src_options, format_func=lambda _k: _src_label_map[_k], key="qa_knowledge_source", help="Pick which papers to search. Choose None in Chatbot Mode for general Q&A.")
    _src_short = _src_short_map[_src_key]
    _src_ready = True if _src_key in ("local", "none") else (_sel_chunks_n > 0 if _src_key == "selected" else _up_chunks_n > 0)

    if _is_chatbot and _src_key == "none":
        _active_desc = "Natural plain-English reply from local <b>Qwen2.5-0.5B-Instruct</b> (no paper lookup; verify factual claims)."
    elif _is_chatbot and _src_ready:
        _active_desc = f"Natural summary using <b>{_qa_html.escape(_src_short)}</b> &mdash; source excerpts stay tucked in a collapsible expander."
    elif not _is_chatbot and _src_ready:
        _active_desc = f"Strict verbatim/evidence-grounded bullets with inline citations from <b>{_qa_html.escape(_src_short)}</b>."
    else:
        _hint_t = "Multi-paper research" if _src_key == "selected" else "Uploaded PDFs"
        _active_desc = f"No analyzed papers found yet &mdash; open <b>{_hint_t}</b> and run analysis first."
    st.markdown(f'<div class="qa-active-strip"><b>Active:</b> {_active_desc}</div>', unsafe_allow_html=True)
    _chat_area = st.container()

    st.markdown("**Quick start prompts**")
    if _is_chatbot and _src_key == "none":
        suggestions = [("Explain Deep Learning", "What is deep learning? Explain it simply with an example."), ("What is RAG?", "What is Retrieval-Augmented Generation and why is it useful?"), ("Compare AI & ML", "What is the difference between AI, machine learning, and deep learning?"), ("Explain Transformers", "How do Transformer models work in simple terms?"), ("Literature Review Tips", "Give 3 practical tips for writing a strong literature review.")]
    elif _src_key in ("selected", "uploaded"):
        suggestions = [("Summarize Papers", "Summarize the key contributions and findings of these papers."), ("Find Research Gaps", "What research gaps or limitations are reported in these papers?"), ("Compare Methods", "Which models or methods are used across these papers?"), ("Find Datasets", "Which datasets are used across these papers?"), ("Key Metrics", "Which evaluation metrics and accuracy results are reported?")]
    else:
        suggestions = [("Summarize Paper", "Summarize the key contributions and findings of the most relevant paper."), ("Find Research Gaps", "What research gaps or limitations are explicitly reported in the relevant papers?"), ("Explain Methodology", "Explain the methodology used in the relevant research papers."), ("Find Datasets", "Which datasets are used in the relevant papers, and how are they described?"), ("Explain Evaluation Metrics", "Which evaluation metrics are reported, and what do they measure?")]
    for _col, (_lbl, _sq) in zip(st.columns(5), suggestions):
        _col.button(_lbl, key=f"suggest_{_lbl.lower().replace(' ', '_').replace('&', 'and').replace('?', '')}", on_click=_set_question_suggestion, args=(_sq,), width="stretch")

    _ph_text = "Ask anything naturally (e.g., What is deep learning?)..." if (_is_chatbot and _src_key == "none") else f"Ask a question over {_src_short}..."
    query = st.text_area("Enter your academic research question:", placeholder=_ph_text, height=82, label_visibility="collapsed", key="research_question")
    _qb1, _qb2 = st.columns([4, 1])
    _send_qa = _qb1.button("Send Message" if _is_chatbot else "Generate Research Answer", type="primary", width="stretch", key="generate_research_answer")
    _qb2.button("Clear Question", key="clear_research_question", on_click=_clear_question, width="stretch")

    if _send_qa:
        if not query.strip():
            with _chat_area:
                st.warning("Please enter a question.")
        elif _src_key in ("selected", "uploaded") and not _src_ready:
            with _chat_area:
                _tab_hint = "Multi-paper research" if _src_key == "selected" else "Uploaded PDFs"
                st.warning(f"No {_src_short} analyzed yet. Open **{_tab_hint}**, run analysis once, then return here.")
        elif _is_chatbot:
            start_time, resource_load_seconds, _chat_ev, _timings, _corpus_n = time.perf_counter(), 0.0, [], {}, 0
            try:
                from src.llm_generator import generate_chat_reply
                with st.spinner("Thinking..." if _src_key == "none" else f"Checking {_src_short} and writing a natural reply..."):
                    if _src_key == "local":
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs; _corpus_n = int(pipeline.index.ntotal)
                        _t0 = time.perf_counter(); _cands = pipeline.retrieve_candidates(query, 20); _timings["retrieval_seconds"] = time.perf_counter() - _t0
                        _t1 = time.perf_counter(); _ranked = pipeline.rerank_candidates(query, _cands); _timings["reranking_seconds"] = time.perf_counter() - _t1
                        _t2 = time.perf_counter(); _sel = pipeline.select_evidence(_ranked, query, 3); _chat_ev = _normalize_qa_evidence(pipeline.extract_clean_evidence(_sel, query)); _timings["selection_and_cleaning_seconds"] = time.perf_counter() - _t2
                    elif _src_key in ("selected", "uploaded"):
                        _src_chunks = (st.session_state.get("workbench_analysis" if _src_key == "selected" else "uploaded_analysis") or {}).get("chunks") or []
                        _corpus_n = len(_src_chunks)
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs
                        _t0 = time.perf_counter(); _chat_ev = _normalize_qa_evidence(retrieve_selected_evidence(query, _src_chunks, pipeline.embedding_model, pipeline.reranker, top_k=3)); _timings["retrieval_seconds"] = time.perf_counter() - _t0
                    _t3 = time.perf_counter(); _reply = generate_chat_reply(query.strip(), history=st.session_state.get("qa_chat_history", []), evidence=_chat_ev if _chat_ev else None, max_new_tokens=120); _timings["answer_generation_seconds"] = time.perf_counter() - _t3
            except Exception as error:
                with _chat_area:
                    st.error(f"Chatbot reply failed: {error}")
            else:
                _origin = "Chatbot Mode — General AI answer from local Qwen2.5-0.5B-Instruct (verify factual claims)" if _src_key == "none" else (f"Chatbot Mode ({_src_short}) — Natural summary + paper context" if _chat_ev else f"Chatbot Mode ({_src_short}) — No strong match; general Qwen2.5-0.5B-Instruct reply")
                st.session_state["qa_chat_history"].append({"role": "user", "text": query.strip()})
                st.session_state["qa_chat_history"].append({"role": "assistant", "mode": "chatbot", "source_key": _src_key, "source_label": _src_short, "text": _reply, "origin": _origin, "evidence": _chat_ev, "cv_summary": None, "cv_issues": [], "cv_error": "", "elapsed": time.perf_counter() - start_time, "resource_load": resource_load_seconds, "timings": _timings, "corpus_chunks": _corpus_n})
        else:
            start_time, resource_load_seconds, _timings, _corpus_n, _cv_sum, _cv_issues, _cv_err_msg = time.perf_counter(), 0.0, {}, 0, None, [], ""
            try:
                if _src_key == "local":
                    with st.spinner("Searching Local Corpus and preparing a cited answer..."):
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs; result = pipeline.answer_question(query)
                    _ans_text = result.get("answer", ""); _ans_origin = result.get("answer_origin", "Answer provenance unavailable"); evidence = _normalize_qa_evidence(result.get("evidence") or []); _timings = dict(result.get("timings") or {}); _corpus_n = int(pipeline.index.ntotal)
                    if evidence:
                        try:
                            from src.citation_validator import validate_citations
                            cat_df, chk_df = _get_validator_tables(); cv_res = validate_citations(_ans_text, evidence, catalog_df=cat_df, chunks_df=chk_df)
                            _cv_sum = cv_res["summary"]; _cv_issues = list(cv_res["issues"][:10])
                        except Exception as cv_err:
                            _cv_err_msg = str(cv_err)
                else:
                    _src_chunks = (st.session_state.get("workbench_analysis" if _src_key == "selected" else "uploaded_analysis") or {}).get("chunks") or []
                    _corpus_n = len(_src_chunks)
                    with st.spinner(f"Searching {_src_short} and preparing a cited answer..."):
                        from src.llm_generator import generate_answer as _qa_generate_answer
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs
                        _t0 = time.perf_counter(); evidence = _normalize_qa_evidence(retrieve_selected_evidence(query, _src_chunks, pipeline.embedding_model, pipeline.reranker, top_k=8)); _timings["retrieval_seconds"] = time.perf_counter() - _t0
                        if not evidence:
                            _ans_text = f"No matching passages were found in {_src_short} to answer this question reliably."; _ans_origin = f"Insufficient retrieved evidence in {_src_short}"
                        else:
                            _t1 = time.perf_counter(); _ans_text = _qa_generate_answer(query.strip(), evidence); _timings["answer_generation_seconds"] = time.perf_counter() - _t1
                            _ans_origin = f"Cited-evidence fallback over {_src_short}" if str(_ans_text).startswith("Evidence fallback (Qwen") else f"Grounded in {_src_short} (session memory; inspect excerpts below)"
            except Exception as error:
                with _chat_area:
                    st.error(f"The research question could not be answered: {error}")
            else:
                st.session_state["qa_chat_history"].append({"role": "user", "text": query.strip()})
                st.session_state["qa_chat_history"].append({"role": "assistant", "mode": "research", "source_key": _src_key, "source_label": _src_short, "text": _ans_text, "origin": _ans_origin, "evidence": evidence, "cv_summary": _cv_sum, "cv_issues": _cv_issues, "cv_error": _cv_err_msg, "elapsed": time.perf_counter() - start_time, "resource_load": resource_load_seconds, "timings": _timings, "corpus_chunks": _corpus_n})

    with _chat_area:
        _history = st.session_state.get("qa_chat_history", [])
        if not _history:
            _w_title = "Ask anything in Chatbot Mode" if (_is_chatbot and _src_key == "none") else (f"Chat naturally with {_qa_html.escape(_src_short)}" if _is_chatbot else f"Ask cited research questions over {_qa_html.escape(_src_short)}")
            _w_sub = "Natural replies from local Qwen2.5-0.5B-Instruct. Switch Knowledge source above to use your papers." if (_is_chatbot and _src_key == "none") else ("Answers summarize relevant excerpts in plain English; source passages stay in the expander below." if _is_chatbot else "Research Mode returns strict evidence-grounded answers with citations. Switch to Chatbot Mode for natural summaries.")
            st.markdown(f'<div class="qa-welcome"><div class="qa-welcome-title">{_w_title}</div><div class="qa-welcome-sub">{_w_sub}</div></div>', unsafe_allow_html=True)
        else:
            for _mi, _msg in enumerate(_history):
                _is_latest = _mi == len(_history) - 1
                if _msg["role"] == "user":
                    with st.chat_message("user"):
                        st.markdown(_msg["text"])
                else:
                    with st.chat_message("assistant"):
                        st.write(_msg["text"])
                        _ev, _msg_mode = _msg.get("evidence") or [], _msg.get("mode", "research")
                        _msg_skey, _msg_slbl = _msg.get("source_key", "local"), _msg.get("source_label", "Local Corpus")
                        _meta_parts = [_qa_html.escape(str(_msg.get("origin") or "")), f'{_msg.get("elapsed", 0.0):.2f}s']
                        if _ev: _meta_parts.insert(1, f"{len(_ev)} source passage(s)")
                        if _msg.get("corpus_chunks", 0): _meta_parts.append(f'{_msg.get("corpus_chunks", 0)} chunks searched')
                        st.markdown('<div class="qa-meta-bar">' + " &bull; ".join(_meta_parts) + "</div>", unsafe_allow_html=True)
                        _cvs = _msg.get("cv_summary")
                        if _cvs:
                            with st.expander(f"Citation & Metadata Screening ({_cvs['valid_citations']}/{_cvs['citations_checked']} valid)", expanded=False):
                                c1, c2, c3, c4 = st.columns(4)
                                c1.metric("Citations Checked", _cvs["citations_checked"]); c2.metric("Valid Citations", _cvs["valid_citations"]); c3.metric("Flagged", _cvs["flagged_citations"]); c4.metric("Lexical Supported", f"{_cvs['lexical_supported_claims']}/{_cvs['total_claims']}")
                                for _iss in _msg.get("cv_issues") or []: st.warning(_iss)
                                st.caption("Lexical and metadata screening only; not semantic entailment/NLI.")
                        elif _msg.get("cv_error"):
                            st.caption(f"Citation screening unavailable: {_msg['cv_error']}")
                        elif _msg_mode == "research" and _msg_skey in ("selected", "uploaded") and _ev:
                            st.caption("Session-source answer: verify claims against the expanded passages below.")
                        if _ev:
                            _exp_lbl = f"Sources used ({len(_ev)} passages from {_msg_slbl})" if _msg_mode == "chatbot" else f"Evidence & Citations ({len(_ev)} passages from {_msg_slbl})"
                            with st.expander(_exp_lbl, expanded=False):
                                for rank, item in enumerate(_ev, start=1):
                                    st.markdown(f"**Evidence {rank} — {item['paper_id']} | Page {item['page']}** `{item['chunk_id']}`")
                                    st.caption(f"{item['title']} | {item['authors']} ({item['year']})" + (f" | DOI: {item['doi']}" if item.get("doi") else ""))
                                    if item.get("paper_url"): st.markdown(f"[Paper link]({item['paper_url']})")
                                    st.write(item["text"])
                                    if rank < len(_ev): st.divider()
                        elif _msg_mode == "research":
                            st.warning(f"No suitable evidence was found in {_msg_slbl} for this question.")
                        if _is_latest:
                            timings = _msg.get("timings") or {}
                            with st.expander("Pipeline stage timings & flow", expanded=False):
                                tc = st.columns(5)
                                tc[0].metric("Resource load", f"{_msg.get('resource_load', 0.0):.2f} sec")
                                tc[1].metric("Retrieval", f"{timings.get('retrieval_seconds', 0):.2f} sec")
                                tc[2].metric("Reranking", f"{timings.get('reranking_seconds', 0):.2f} sec")
                                tc[3].metric("Evidence selection", f"{timings.get('selection_and_cleaning_seconds', 0):.2f} sec")
                                tc[4].metric("Answer generation", f"{timings['answer_generation_seconds']:.2f} sec" if "answer_generation_seconds" in timings else "Skipped (no evidence)")
                                _flow = f"Chatbot Mode ({_msg_slbl}): Question -> History -> " + ("Excerpts -> " if _ev else "") + "Qwen2.5-0.5B-Instruct" if _msg_mode == "chatbot" else ("Research Mode (Local Corpus): FAISS -> MS MARCO -> Evidence Selection -> Qwen2.5-0.5B-Instruct" if _msg_skey == "local" else f"Research Mode ({_msg_slbl}): In-Memory Retrieval & Reranking -> Qwen2.5-0.5B-Instruct")
                                st.info(_flow)


with discovery_tab:
    # [5TAB_BANNER:discovery]
    _render_tab_banner("OpenAlex + Crossref (Live)", "<strong>Use when:</strong> you want to search online papers, inspect abstracts, and shortlist records to send into <b>Multi-paper research</b>.", tone="sky")
    st.subheader("Discover scholarly literature")
    st.write(
        "Search OpenAlex and Crossref for scholarly records. Discovery returns "
        "metadata and indexed abstracts; use Multi-paper research to retrieve "
        "accessible full text, compare evidence, identify gaps, and draft an outline."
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
        "Maximum results", min_value=1, max_value=30, value=20
    )
    if st.button("Search OpenAlex and Crossref", key="search_openalex"):
        if not topic.strip():
            st.warning("Enter a research topic before searching.")
        else:
            try:
                from src.academic_search import search_across_sources

                with st.spinner("Searching OpenAlex and Crossref..."):
                    found, source_errors = search_across_sources(
                        topic, max_results=result_limit
                    )
                    st.session_state["openalex_results"] = found
                    st.session_state["discovery_source_errors"] = source_errors
                    st.session_state["openalex_error"] = ""
                    st.session_state["discovery_last_topic"] = topic.strip()
                    st.session_state.pop("disc_sent_notice", None)
                    st.session_state["disc_selected_keys"] = set()
                    st.session_state["disc_editor_ver"] = st.session_state.get("disc_editor_ver", 0) + 1
            except (requests.RequestException, ValueError) as error:
                st.session_state["openalex_results"] = []
                st.session_state["openalex_error"] = str(error)

    if st.session_state.get("openalex_error"):
        st.error(
            "Scholarly search failed. The existing local-corpus Q&A remains "
            f"available. Details: {st.session_state['openalex_error']}"
        )

    for source_error in st.session_state.get("discovery_source_errors", []):
        st.warning(f"Partial discovery result: {source_error}")

    _raw_disc = st.session_state.get("openalex_results", [])
    _filtered_disc = []
    if _raw_disc:
        import re as _re
        from src.academic_search import (
            build_discovery_csv_bytes,
            build_discovery_markdown,
            build_discovery_rows,
            classify_record_type,
            clean_discovery_abstract,
            sort_papers_by_priority,
        )
        from src.pdf_reports import discovery_literature_pdf

        _sorted_disc = sort_papers_by_priority(_raw_disc)
        _fc1, _fc2, _fc3, _fc4 = st.columns(4)
        _only_abs = _fc1.checkbox("Only with abstract", key="disc_only_abs")
        _only_pdf = _fc2.checkbox("Only with PDF URL", key="disc_only_pdf")
        _hide_pb = _fc3.checkbox("Hide preprints / books", key="disc_hide_pb")
        _hide_nonpaper = _fc4.checkbox("Hide figures / tables / supplements", value=True, key="disc_hide_nonpaper")

        for _p in _sorted_disc:
            _meta = classify_record_type(_p)
            _cabs = clean_discovery_abstract(_p.get("abstract"))
            if _only_abs and not _cabs:
                continue
            if _only_pdf and not _p.get("pdf_url"):
                continue
            if _hide_pb and (_meta["is_preprint"] or _meta["is_book"]):
                continue
            if _hide_nonpaper and _re.match(
                r"^\s*(?:figure|fig\.?|table|supplemental\s+information|supplementary|appendix|erratum|correction|session\s+details?)\b",
                str(_p.get("title") or ""),
                flags=_re.IGNORECASE,
            ):
                continue
            _filtered_disc.append(_p)

        _active_topic = st.session_state.get("discovery_last_topic") or topic.strip() or "literature"
        _slug = _re.sub(r"[^a-zA-Z0-9]+", "_", _active_topic.lower()).strip("_")[:48] or "literature"
        _rows = build_discovery_rows(_filtered_disc)
        _n_high = sum(r["priority_tier"] == "High" for r in _rows)
        st.caption(
            f"Sorted High -> Low priority (metadata screening aid). Showing {len(_rows)} of {len(_sorted_disc)} records "
            f"({_n_high} High priority, {sum(r['abstract_status'] == 'Indexed' for r in _rows)} with abstract, "
            f"{sum(bool(r['pdf_url']) for r in _rows)} with PDF URL)."
        )

        _selected_disc = []
        if _rows:
            import hashlib as _hl

            def _paper_key(_paper):
                return (
                    str(_paper.get("doi") or "").strip().lower()
                    or str(_paper.get("url") or "").strip().lower()
                    or str(_paper.get("title") or "").strip().lower()
                )

            _valid_keys = {_paper_key(_p) for _p in _filtered_disc}
            _saved_sel = set(st.session_state.get("disc_selected_keys", set())) & _valid_keys
            st.session_state["disc_selected_keys"] = _saved_sel

            _ed_ver = st.session_state.get("disc_editor_ver", 0)
            _sig = _hl.md5("|".join(_paper_key(_p) for _p in _filtered_disc).encode("utf-8")).hexdigest()[:8]

            def _set_disc_sel(keys_to_set):
                st.session_state["disc_selected_keys"] = set(keys_to_set)
                st.session_state["disc_editor_ver"] = st.session_state.get("disc_editor_ver", 0) + 1

            _sq1, _sq2, _sq3, _sq4 = st.columns(4)
            _sq1.button(
                "Select all shown",
                key="disc_sel_all",
                width="stretch",
                on_click=_set_disc_sel,
                args=([_paper_key(_p) for _p in _filtered_disc],),
            )
            _sq2.button(
                "Only with abstract",
                key="disc_sel_abs",
                width="stretch",
                on_click=_set_disc_sel,
                args=([_paper_key(_p) for _p in _filtered_disc if clean_discovery_abstract(_p.get("abstract"))],),
            )
            _sq3.button(
                "Only High priority",
                key="disc_sel_high",
                width="stretch",
                on_click=_set_disc_sel,
                args=([_paper_key(_p) for _p in _filtered_disc if (_p.get("priority_tier") or "") == "High"],),
            )
            _sq4.button(
                "Clear ticks",
                key="disc_sel_clear",
                width="stretch",
                on_click=_set_disc_sel,
                args=([],),
            )

            with st.expander("Select papers & literature table preview (High -> Low priority)", expanded=True):
                _ed_input = [
                    {
                        "Select": _paper_key(_p) in _saved_sel,
                        "#": r["index"],
                        "Priority": f"{r['priority_tier']} ({r['priority_score']}/22)",
                        "Title": r["title"],
                        "Authors": r["authors"],
                        "Year": r["year"],
                        "Source": r["source"],
                        "Type": r["record_type"],
                        "Abstract": r["abstract_status"],
                        "Reported Excerpt": r["excerpt"],
                        "DOI": r["doi"] or "Not provided",
                        "PDF URL": r["pdf_url"] or "No",
                    }
                    for r, _p in zip(_rows, _filtered_disc)
                ]
                _edited = st.data_editor(
                    _ed_input,
                    key=f"disc_editor_{_ed_ver}_{_sig}",
                    hide_index=True,
                    width="stretch",
                    disabled=[
                        "#", "Priority", "Title", "Authors", "Year", "Source",
                        "Type", "Abstract", "Reported Excerpt", "DOI", "PDF URL",
                    ],
                    column_config={
                        "Select": st.column_config.CheckboxColumn(
                            "Select",
                            help="Tick only the papers you want to export or send next",
                        ),
                    },
                )
                _picked_idx = {int(_er["#"]) - 1 for _er in _edited if _er.get("Select")}
                _selected_disc = [_p for _i, _p in enumerate(_filtered_disc) if _i in _picked_idx]
                st.session_state["disc_selected_keys"] = {_paper_key(_p) for _p in _selected_disc}

            _export_disc = _selected_disc if _selected_disc else _filtered_disc
            if _selected_disc:
                st.info(
                    f"Selected {len(_selected_disc)} of {len(_filtered_disc)} papers. "
                    f"Downloads and the Send button below will use only these {len(_selected_disc)} selected papers."
                )
            else:
                st.caption(
                    "Tick checkboxes in the Select column above (2, 8, 18, etc.) to send or download only specific papers."
                )

            _d1, _d2, _d3 = st.columns(3)
            _d1.download_button(
                "Download Table (CSV)",
                data=build_discovery_csv_bytes(_export_disc),
                file_name=f"literature_table_{_slug}.csv",
                mime="text/csv",
                width="stretch",
                key="disc_dl_csv",
            )
            _d2.download_button(
                "Download Table (Markdown)",
                data=build_discovery_markdown(_active_topic, _export_disc).encode("utf-8"),
                file_name=f"literature_table_{_slug}.md",
                mime="text/markdown",
                width="stretch",
                key="disc_dl_md",
            )
            _d3.download_button(
                "Download Combined PDF",
                data=discovery_literature_pdf(_active_topic, _export_disc),
                file_name=f"literature_discovery_{_slug}.pdf",
                mime="application/pdf",
                width="stretch",
                key="disc_dl_pdf",
            )

            def _send_disc_to_workbench(sent_papers, sent_topic, was_handpicked):
                for _k in (
                    "workbench_analysis", "workbench_availability", "workbench_claim_result",
                    "workbench_crossref_checks", "workbench_citations", "workbench_question",
                ):
                    st.session_state.pop(_k, None)
                st.session_state["workbench_results"] = list(sent_papers)
                st.session_state["workbench_topic"] = sent_topic
                st.session_state["workbench_selected"] = []
                st.session_state["wb_preselect_sent"] = bool(was_handpicked)
                st.session_state["workbench_search_errors"] = []
                if was_handpicked:
                    st.session_state["disc_sent_notice"] = (
                        f"Sent ONLY your {len(sent_papers)} selected papers to Multi-paper research (pre-selected there). "
                        "Open the Multi-paper research tab and click 'Retrieve and analyze selected papers'."
                    )
                else:
                    st.session_state["disc_sent_notice"] = (
                        f"Sent all {len(sent_papers)} candidate papers to Multi-paper research. "
                        "Open the Multi-paper research tab to choose specific papers (up to 30)."
                    )

            _send_label = (
                f"Send {len(_selected_disc)} selected papers to Multi-paper research ->"
                if _selected_disc
                else f"Send all {len(_filtered_disc)} papers to Multi-paper research ->"
            )
            st.button(
                _send_label,
                key="send_disc_to_wb",
                type="primary",
                width="stretch",
                on_click=_send_disc_to_workbench,
                args=(list(_export_disc), _active_topic, bool(_selected_disc)),
            )
            if st.session_state.get("disc_sent_notice"):
                st.success(st.session_state["disc_sent_notice"])
        else:
            st.info("No records match the current filters.")

    for number, paper in enumerate(_filtered_disc, start=1):
        _rec_meta = classify_record_type(paper)
        _clean_abs = clean_discovery_abstract(paper.get("abstract"))
        _pt = paper.get("priority_tier") or "Low"
        _ps = paper.get("priority_score") if paper.get("priority_score") is not None else 0
        with st.expander(f"{number}. [{_pt}] {paper['title']}", expanded=number == 1):
            st.caption(
                f"Priority: {_pt} ({_ps}/22)  |  Source: {paper.get('source_database') or 'Scholarly index'}  |  Type: {_rec_meta['label']}"
            )
            st.write(f"**Authors:** {paper.get('authors') or 'Not provided'}")
            st.write(f"**Year:** {paper.get('year') or 'Not provided'}")
            st.write(f"**DOI:** {paper.get('doi') or 'Not provided'}")
            if paper.get("url"):
                st.markdown(f"[Scholarly record]({paper['url']})")
            if _clean_abs:
                st.markdown("**Indexed abstract (not full text):**")
                st.write(_clean_abs)
            else:
                st.info("No indexed abstract was returned.")
            if paper.get("pdf_url"):
                st.markdown(f"[PDF source URL]({paper['pdf_url']})")
            else:
                st.write("No PDF URL was returned.")

            from src.citation_validator import normalize_doi as _norm_doi
            doi = _norm_doi(paper.get("doi") or "")
            verified_local_match = False
            local_check_ok = False
            if doi:
                try:
                    _, _, active_dois = _get_corpus_summary()
                    local_check_ok = True
                    verified_local_match = doi in active_dois
                except Exception:
                    local_check_ok = False
            if verified_local_match:
                st.success("A matching DOI is already present in the verified local corpus.")
            elif doi and not local_check_ok:
                st.caption(
                    "Local-corpus matching could not be checked; this discovery "
                    "record has not been added to the current session corpus."
                )
            else:
                st.caption(
                    "Discovered metadata only; this result has not been "
                    "downloaded or verified in the local processed corpus."
                )

with draft_tab:
    # [5TAB_BANNER:draft]
    _render_tab_banner(f"Local Corpus ({paper_count} papers, {chunk_count} chunks)" if _corpus_load_ok else "Local Corpus (Pre-indexed)", "<strong>Use when:</strong> you want gap points and a citation-linked outline from the <b>pre-indexed Local Corpus</b> (not online selected papers).", tone="teal")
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
    # [5TAB_BANNER:workbench]
    _render_tab_banner("Selected Papers (In-Memory)", "<strong>Use when:</strong> you want the <b>Literature Table</b>, recurring gaps, claim check, and working draft from selected online papers (then chat with them in <b>Research Q&amp;A</b>).", tone="amber")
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
        value=20,
        key="workbench_limit",
    )
    if st.button("Search OpenAlex and Crossref", key="workbench_search"):
        for key in (
            "workbench_results", "workbench_analysis", "workbench_search_errors",
            "workbench_availability", "workbench_claim_result", "workbench_crossref_checks",
            "workbench_citations",
        ):
            st.session_state.pop(key, None)
        st.session_state["workbench_selected"] = []
        st.session_state.pop("wb_preselect_sent", None)
        st.session_state.pop("workbench_question", None)
        if not research_topic.strip():
            st.warning("Enter a research topic.")
        else:
            try:
                from src.academic_search import search_across_sources, sort_papers_by_priority

                with st.spinner("Searching scholarly indexes..."):
                    records, source_errors = search_across_sources(
                        research_topic, max_results=search_limit
                    )
                st.session_state["workbench_results"] = sort_papers_by_priority(records)
                st.session_state["workbench_search_errors"] = source_errors
            except Exception as error:
                st.session_state["workbench_search_errors"] = [str(error)]
                st.session_state["workbench_results"] = []

    for error in st.session_state.get("workbench_search_errors", []):
        st.warning(f"Some scholarly search results may be unavailable: {error}")

    records = st.session_state.get("workbench_results", [])
    if records:
        from src.academic_search import (
            build_discovery_rows,
            clean_discovery_abstract,
            sort_papers_by_priority,
        )

        records = sort_papers_by_priority(records)
        st.session_state["workbench_results"] = records
        _wb_rows = build_discovery_rows(records)
        labels = {}
        _abs_labels = []
        for _r, _paper in zip(_wb_rows, records):
            _lbl = (
                f"{_r['index']}. [{_r['priority_tier']} {_r['priority_score']}/22] "
                f"{_r['title']} | {_r['source']} | {_r['year']} | {_r['doi'] or 'DOI unavailable'}"
            )
            labels[_lbl] = _paper
            if _r["abstract_status"] == "Indexed":
                _abs_labels.append(_lbl)

        with st.expander("Candidate papers sorted High -> Low priority", expanded=True):
            st.dataframe(
                [
                    {
                        "#": r["index"],
                        "Priority": f"{r['priority_tier']} ({r['priority_score']}/22)",
                        "Title": r["title"],
                        "Year": r["year"],
                        "Source": r["source"],
                        "Type": r["record_type"],
                        "Abstract": r["abstract_status"],
                        "PDF URL": "Yes" if r["pdf_url"] else "No",
                    }
                    for r in _wb_rows
                ],
                width="stretch",
                hide_index=True,
            )

        if st.session_state.pop("wb_preselect_sent", False):
            st.session_state["workbench_selected"] = list(labels)
        elif "workbench_selected" not in st.session_state:
            st.session_state["workbench_selected"] = []
        else:
            st.session_state["workbench_selected"] = [
                _x for _x in st.session_state["workbench_selected"] if _x in labels
            ]

        def _set_wb_sel(vals):
            st.session_state["workbench_selected"] = list(vals)

        _qb1, _qb2, _qb3, _qb4 = st.columns(4)
        _qb1.button(
            "Select top 10 (with abstract)",
            key="wb_sel_top10",
            width="stretch",
            on_click=_set_wb_sel,
            args=(_abs_labels[:10],),
        )
        _qb2.button(
            "Select top 18 (with abstract)",
            key="wb_sel_top18",
            width="stretch",
            on_click=_set_wb_sel,
            args=(_abs_labels[:18],),
        )
        _qb3.button(
            "Select all shown",
            key="wb_sel_all",
            width="stretch",
            on_click=_set_wb_sel,
            args=(list(labels),),
        )
        _qb4.button(
            "Clear selection",
            key="wb_sel_clear",
            width="stretch",
            on_click=_set_wb_sel,
            args=([],),
        )

        selected_labels = st.multiselect(
            "Select papers to analyze (up to 30; nothing auto-selected from search)",
            options=list(labels),
            key="workbench_selected",
        )
        if len(selected_labels) > 30:
            st.warning("Select at most 30 papers per analysis run.")
            selected_labels = selected_labels[:30]

        analysis_mode = st.radio(
            "Analysis mode",
            options=[
                "Fast Abstract Analysis (1-2 sec, recommended for 10-15 papers)",
                "Deep Full-Text PDF Analysis (slower: downloads PDFs + loads CPU models)",
            ],
            index=0,
            key="workbench_mode",
        )
        analysis_question = st.text_input(
            "Research question for evidence retrieval",
            value=f"What do these papers report about {research_topic.strip() or st.session_state.get('discovery_last_topic') or 'these selected papers'}?",
            key="workbench_question",
        )
        if st.button("Retrieve and analyze selected papers", key="workbench_analyze", type="primary"):
            _eff_topic = (
                research_topic.strip()
                or str(st.session_state.get("discovery_last_topic") or "").strip()
                or "selected literature"
            )
            if not selected_labels:
                st.warning("Select at least one paper.")
            else:
                from src.academic_search import extract_fast_abstract_analysis
                from src.paper_drafter import build_research_paper_draft

                selected_papers = [labels[label] for label in selected_labels]
                st.session_state.pop("workbench_analysis", None)
                st.session_state.pop("workbench_availability", None)
                st.session_state.pop("workbench_claim_result", None)
                st.session_state.pop("workbench_citations", None)
                st.session_state.pop("workbench_crossref_checks", None)

                if analysis_mode.startswith("Fast Abstract"):
                    corpus = None
                    try:
                        with st.status("Extracting Problem, Objectives, Methodology & Gaps...", expanded=True) as _wb_status:
                            st.write(f"Step 1/3: Screening {len(selected_papers)} selected records and cleaning indexed abstracts...")
                            fast_res = extract_fast_abstract_analysis(
                                selected_papers, topic=_eff_topic, question=analysis_question.strip()
                            )
                            corpus = {
                                "papers": fast_res["papers"],
                                "chunks": fast_res["chunks"],
                                "errors": fast_res["errors"],
                            }
                            if not fast_res["chunks"]:
                                st.session_state["workbench_availability"] = corpus
                                _wb_status.update(label="No indexed abstracts found in selection", state="error")
                                raise ValueError("No selected record provided an indexed abstract.")
                            st.write(
                                f"Step 2/3: Extracted structured fields from {fast_res['indexed_count']} indexed abstracts "
                                f"({fast_res['missing_count']} missing honestly flagged)."
                            )
                            st.write("Step 3/3: Assembling synthesized gaps, draft outline, and export files...")
                            draft = build_research_paper_draft(
                                _eff_topic, fast_res["comparison"], fast_res["gaps"], fast_res["papers"]
                            )
                            _wb_status.update(
                                label=f"Done! Analyzed {fast_res['indexed_count']} of {len(selected_papers)} selected papers (fast abstract mode).",
                                state="complete",
                            )
                        st.session_state["workbench_analysis"] = {
                            "topic": _eff_topic,
                            "question": analysis_question,
                            "mode": "fast_abstract",
                            "fast_analysis": fast_res,
                            "answer": fast_res["answer"],
                            "answer_grounded": fast_res["answer_grounded"],
                            "answer_support": fast_res["answer_support"],
                            "answer_error": "",
                            "papers": fast_res["papers"],
                            "chunks": fast_res["chunks"],
                            "evidence": fast_res["evidence"],
                            "comparison": fast_res["comparison"],
                            "gaps": fast_res["gaps"],
                            "draft": draft,
                            "metadata_checks": fast_res["metadata_checks"],
                            "errors": fast_res["errors"],
                        }
                    except Exception as error:
                        if corpus is not None and not corpus.get("chunks"):
                            st.warning(
                                "None of the selected records supplied an indexed abstract. "
                                "Select papers marked Abstract=Indexed, or switch to Deep Full-Text PDF Analysis."
                            )
                        else:
                            st.error(f"Fast abstract analysis failed: {error}")
                else:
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

                    corpus = None
                    try:
                        with st.status("Running deep full-text PDF analysis...", expanded=True) as _wb_status:
                            st.write(f"Step 1/4: Fetching accessible PDFs / abstracts for {len(selected_papers)} selected papers...")
                            corpus = build_research_corpus(selected_papers)
                            if not corpus["chunks"]:
                                st.session_state["workbench_availability"] = corpus
                                _wb_status.update(label="No readable content found", state="error")
                                raise ValueError(
                                    "No selected record provided readable PDF text or an indexed abstract."
                                )
                            st.write(f"Step 2/4: Built {len(corpus['chunks'])} chunks. Loading local embedding & reranking models (CPU cold load may take ~70s)...")
                            pipeline = load_models()
                            st.write("Step 3/4: Retrieving top evidence passages per paper...")
                            evidence = []
                            for _pi, paper in enumerate(corpus["papers"], start=1):
                                paper_chunks = [
                                    item for item in corpus["chunks"]
                                    if item["paper_id"] == paper_id_for_record(paper)
                                ]
                                st.write(f"  - Retrieving paper {_pi}/{len(corpus['papers'])}: {paper.get('title', 'Untitled')[:70]}")
                                evidence.extend(
                                    retrieve_selected_evidence(
                                        analysis_question,
                                        paper_chunks,
                                        pipeline.embedding_model,
                                        pipeline.reranker,
                                        top_k=3,
                                    )
                                )
                            st.write("Step 4/4: Generating cited answer, comparison table, gaps & draft...")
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
                                _eff_topic, comparison, gaps, corpus["papers"]
                            )
                            metadata_checks = verify_paper_metadata(corpus["papers"])
                            _wb_status.update(label="Deep full-text analysis complete.", state="complete")
                        st.session_state["workbench_analysis"] = {
                            "topic": _eff_topic,
                            "question": analysis_question,
                            "mode": "deep_pdf",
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
        import html as _html
        import re as _re_wb
        from src.research_workflow import evaluate_workflow, verify_claim_support
        from src.topic_report import build_topic_research_report
        from src.pdf_reports import comparison_report_pdf

        _wb_slug = (
            _re_wb.sub(r"[^a-zA-Z0-9]+", "_", str(analysis.get("topic") or "analysis").lower()).strip("_")[:48]
            or "analysis"
        )
        full_text_count = sum(
            paper.get("content_status") == "full_text_pdf"
            for paper in analysis["papers"]
        )
        abstract_count = sum(
            paper.get("content_status") in ("indexed_abstract", "abstract_only")
            for paper in analysis["papers"]
        )
        unavailable_count = sum(
            paper.get("content_status") == "unavailable"
            for paper in analysis["papers"]
        )
        _fast_data = analysis.get("fast_analysis")
        _mode_label = "Fast Abstract Screening" if _fast_data else "Deep Full-Text PDF Analysis"
        _prepared_count = len(analysis["papers"]) - unavailable_count

        st.markdown(
            f'<div class="lit-hero-bar">'
            f'<div class="lit-title">{_html.escape(_mode_label)} &mdash; {_html.escape(str(analysis.get("topic") or "Selected Papers"))}</div>'
            f'<div class="lit-sub">Start with the Literature Table &amp; Gaps below, then explore Answer &amp; Evidence, Paper Details, or Exports.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.success(
            f"Prepared {_prepared_count} of {len(analysis['papers'])} selected records "
            f"into {len(analysis['chunks'])} evidence chunks "
            f"({full_text_count} full-text PDFs, {abstract_count} abstracts)."
        )
        _sc1, _sc2, _sc3, _sc4 = st.columns(4)
        _sc1.metric("Selected Papers", len(analysis["papers"]))
        _sc2.metric("Full-Text PDFs", full_text_count)
        _sc3.metric("Abstract Only", abstract_count)
        _sc4.metric("Unavailable", unavailable_count)

        if analysis["errors"] or unavailable_count:
            with st.expander(f"Retrieval notes & skipped records ({len(analysis['errors'])})", expanded=False):
                for error in analysis["errors"]:
                    st.warning(error)
                if unavailable_count or (not _fast_data and abstract_count):
                    st.caption("Tip: If a publisher blocked automated PDF download (e.g., IEEE/ACM/SSRN), download the PDF manually and add it in the Uploaded PDFs tab.")

        def _fmt_authors(_val, _yr):
            if isinstance(_val, (list, tuple)):
                _parts = [str(x).strip() for x in _val if str(x or "").strip()]
            else:
                _raw_a = str(_val or "").strip()
                _parts = [x.strip() for x in _raw_a.split(",") if x.strip()] if _raw_a.lower() not in ("", "nan", "none", "not provided") else []
            if len(_parts) > 3:
                _a_txt = ", ".join(_parts[:3]) + " et al."
            elif _parts:
                _a_txt = ", ".join(_parts)
            else:
                _a_txt = "Not provided"
            _y_txt = str(_yr or "").strip()
            if _y_txt.lower() in ("", "nan", "none", "not provided"):
                return _a_txt
            return f"{_a_txt} ({_y_txt})"

        def _join_unique_passages(_lists, _empty_msg):
            _seen = set()
            _items = []
            for _plist in _lists:
                for _psg in (_plist or []):
                    if isinstance(_psg, dict):
                        _qt = str(_psg.get("quote") or "").strip()
                        _ct = str(_psg.get("citation") or "").strip()
                        _norm = _re_wb.sub(r"\s+", " ", _qt).strip().lower()
                        if _norm and _norm not in _seen:
                            _seen.add(_norm)
                            _items.append(f"{_qt} {_ct}".strip())
                    else:
                        _qt = str(_psg or "").strip()
                        if not _qt or _qt.lower().startswith(("not reported", "not available", "no directly matching")):
                            continue
                        _norm = _re_wb.sub(r"\s+", " ", _qt).strip().lower()
                        if _norm not in _seen:
                            _seen.add(_norm)
                            _items.append(_qt)
            return "\n\n".join(_items) if _items else _empty_msg

        _paper_by_id = {str(p.get("paper_id") or ""): p for p in analysis["papers"]}
        _lit_rows = []
        if _fast_data:
            for _r in _fast_data["paper_rows"]:
                _st_flag = "Abstract only" if _r["abstract_status"] == "Indexed" else "Unavailable"
                _prob = str(_r.get("Problem") or "").strip()
                _theme = _r["title"] if (not _prob or _prob.lower().startswith("not ")) else f"{_r['title']}\n\nFocus: {_prob}"
                _lit_rows.append({
                    "Authors": _fmt_authors(_r.get("authors"), _r.get("year")),
                    "Theme": _theme,
                    "Method": _join_unique_passages([[_r.get("Methodology")], [_r.get("Datasets")]], "Not stated in abstract"),
                    "Core Contribution": _join_unique_passages([[_r.get("Objectives")]], "Not stated in abstract"),
                    "Key Finding": _join_unique_passages([[_r.get("Metrics / Findings")]], "Not stated in abstract"),
                    "Limitation": _join_unique_passages([[_r.get("Limitations / Gaps")]], "Not stated in abstract"),
                    "Source": _st_flag,
                })
        else:
            for _row in analysis["comparison"]:
                _pid = str(_row.get("paper_id") or "")
                _p = _paper_by_id.get(_pid, {})
                _cs = str(_p.get("content_status") or _row.get("content_type") or "unavailable")
                _pgs = sorted({
                    int(_m) for _f in ("Objectives", "Methodology", "Models", "Datasets", "Evaluation metrics", "Findings", "Limitations")
                    for _psg in _row.get(_f, [])
                    for _m in _re_wb.findall(r"p\.\s*(\d+)", str(_psg.get("citation") or ""))
                })
                if _cs == "full_text_pdf":
                    _src_lbl = f"Full PDF (p. {', '.join(str(x) for x in _pgs[:6])})" if _pgs else "Full PDF"
                elif _cs in ("indexed_abstract", "abstract_only"):
                    _src_lbl = "Abstract only"
                else:
                    _src_lbl = "Unavailable"
                _lit_rows.append({
                    "Authors": _fmt_authors(_p.get("authors"), _p.get("year")),
                    "Theme": _row.get("title") or _p.get("title") or "Untitled",
                    "Method": _join_unique_passages([_row.get("Methodology"), _row.get("Models"), _row.get("Datasets")], "Not stated in extracted text"),
                    "Core Contribution": _join_unique_passages([_row.get("Objectives")], "Not stated in extracted text"),
                    "Key Finding": _join_unique_passages([_row.get("Findings"), _row.get("Evaluation metrics")], "Not stated in extracted text"),
                    "Limitation": _join_unique_passages([_row.get("Limitations")], "Not stated in extracted text"),
                    "Source": _src_lbl,
                })

        topic_report_markdown = build_topic_research_report(analysis)
        single_paper = len(analysis["papers"]) == 1
        fields = (
            "Objectives", "Methodology", "Models", "Datasets",
            "Evaluation metrics", "Findings", "Limitations",
        )
        # --- Compact black-book-ready Literature Table formatter (zero LLM, purely deterministic) ---
        _sup_clean_re = _re_wb.compile(
            r"\b(AttGAN|GDWCT|StarGAN|StyleGAN2?|CycleGAN|BigGAN|ProGAN|FaceForensics|Celeb-DF|DFDC|Deepfakes?)"
            r"([a-d])(?=real|fake|images?|datasets?|and\b|[\s,.;:)\]]|$)"
        )
        def _clean_sup(_s):
            _t = str(_s or "")
            return _sup_clean_re.sub(
                lambda _m: f"{_m.group(1)} " if (_m.end() < len(_t) and _t[_m.end()].isalpha()) else _m.group(1),
                _t,
            )

        def _short_authors(_raw, _yr):
            if isinstance(_raw, (list, tuple)):
                _parts = [str(x).strip() for x in _raw if str(x or "").strip()]
            else:
                _txt = str(_raw or "").strip()
                _parts = [x.strip() for x in _txt.split(",") if x.strip()] if _txt.lower() not in ("", "nan", "none", "not provided") else []
            def _last(_nm):
                _nm = _re_wb.sub(r"\s+", " ", _nm).strip()
                _tk = _nm.split()
                if len(_tk) >= 2 and len(_tk[-1].rstrip(".")) == 1:
                    return _nm
                return _tk[-1] if _tk else _nm
            if len(_parts) > 2:
                _a = f"{_last(_parts[0])} et al."
            elif len(_parts) == 2:
                _a = f"{_last(_parts[0])} & {_last(_parts[1])}"
            elif len(_parts) == 1:
                _a = _last(_parts[0])
            else:
                _a = "Not provided"
            _y = str(_yr or "").strip()
            return _a if _y.lower() in ("", "nan", "none", "not provided") else f"{_a} ({_y})"

        _lead_fluff_re = _re_wb.compile(
            r"^(?:motivated by this,?\s*|but,?\s*|however,?\s*|"
            r"in this (?:present )?(?:paper|work|study|research),?\s*|"
            r"the primary aim of our research study is to\s*|"
            r"this (?:paper|study|work|research)\s+(?:presents|proposes|introduces|conducts|aims to|evaluates)\s+(?:a\s+|an\s+)?|"
            r"to overcome this new challenge,?\s*|"
            r"through successful performance on [^,]+,\s*|"
            r"experimental results? (?:show|indicate|demonstrate) that\s*|"
            r"our experimental results? (?:on [^ ]+(?: [^ ]+){0,3} )?(?:show|indicate|demonstrate) that\s*|"
            r"results? (?:show|shows|indicate|demonstrate) that\s*|"
            r"these insights imply that\s*|"
            r"the proposed (?:model|approach|method|framework|dfp approach)\s+|"
            r"we (?:use|propose|introduce|present|evaluate)\s+|"
            r"leveraging\s+)",
            _re_wb.IGNORECASE,
        )
        def _trim_clause(_txt, _limit=135, _first_sent=True):
            _s = _re_wb.sub(r"\[[^\]]+\]", "", _clean_sup(_txt))
            _s = _re_wb.sub(r"\s+", " ", _s).strip(" .;:")
            if not _s or _s.lower().startswith(("not stated", "not reported", "not available", "no directly matching")):
                return ""
            if _first_sent:
                _s = _re_wb.split(r"(?<=[.!?])\s+(?=[A-Z])", _s, maxsplit=1)[0].strip(" .")
            for _ in range(3):
                _nxt = _lead_fluff_re.sub("", _s).strip()
                if _nxt == _s or len(_nxt) < 16:
                    break
                _s = _nxt
            if _s:
                _s = _s[0].upper() + _s[1:]
            if len(_s) <= _limit:
                return _s
            return _s[:_limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."

        _model_lex = (
            ("DINOv2", r"\bdinov2\b"),
            ("AIMv2", r"\baimv2\b"),
            ("OpenCLIP ViT-L/14", r"\bopenclip.?s?\s+vit[- ]l/14\b"),
            ("ViT", r"\b(?:vision transformer\w*|vit)\b"),
            ("EfficientNetV2S", r"\befficientnetv2s?\b"),
            ("MobileNetV2", r"\bmobilenetv2\b"),
            ("MobileNet", r"\bmobile\s*net\b"),
            ("Xception", r"\bxception\b"),
            ("NAS-Net", r"\bnas[- ]?net\b"),
            ("VGG16", r"\bvgg[- ]?16\b"),
            ("ResNet", r"\bresnet\d*\b"),
            ("YOLOv8", r"\byolov8\b"),
            ("D-CNN", r"\bd[- ]cnn\b|\bdeep[- ]cnn\b"),
            ("CNN-LSTM", r"\bcnn[- ]lstm\b"),
            ("CNN", r"\bcnns?\b|\bconvolutional neural networks?\b"),
            ("LSTM", r"\blstm\b|\blong short[- ]term memory\b"),
            ("VLMs (ChatGPT, Claude, Gemini, Grok)", r"\bchatgpt\b.*\bclaude\b.*\bgemini\b"),
            ("Transfer Learning", r"\btransfer learning\b"),
            ("Ensemble", r"\bensemble\b"),
            ("Hybrid", r"\bhybrid\b"),
        )
        _opt_lex = (
            ("BCE loss", r"\bbinary[- ]cross[- ]?entropy\b|\bbce\b"),
            ("Adam", r"\badam\b"),
            ("Zero-shot", r"\bzero[- ]shot\b"),
            ("Fine-tuning", r"\bfine[- ]tun(?:ed|ing)\b"),
        )
        _data_lex = (
            ("DF-Wild", r"\bdf[- ]wild\b"),
            ("FaceForensics++", r"\bfaceforensics(?:\+\+)?\b|\bff\+\+\b"),
            ("Celeb-DF", r"\bceleb[- ]df\b"),
            ("DFDC", r"\bdfdc\b"),
            ("AttGAN", r"\battgan\b"),
            ("GDWCT", r"\bgdwct\b"),
            ("StyleGAN2", r"\bstylegan2\b"),
            ("StyleGAN", r"\bstylegan\b(?!2)"),
            ("StarGAN", r"\bstargan\b"),
        )
        def _extract_tags(_txt, _lex):
            _out = []
            for _lbl, _pat in _lex:
                if _re_wb.search(_pat, _txt, _re_wb.IGNORECASE):
                    if _lbl == "CNN" and any(x in _out for x in ("D-CNN", "CNN-LSTM")):
                        continue
                    if _lbl == "LSTM" and "CNN-LSTM" in _out:
                        continue
                    if _lbl == "MobileNet" and "MobileNetV2" in _out:
                        continue
                    if _lbl == "ViT" and "OpenCLIP ViT-L/14" in _out:
                        continue
                    _out.append(_lbl)
            return _out

        def _compact_method(_meth, _data="", _full=""):
            _combo = _clean_sup(f"{_meth} {_data}").strip()
            _sents = [s.strip() for s in _re_wb.split(r"(?<=[.!?])\s+", _combo) if s.strip()]
            _prim_parts, _cmp_parts = [], []
            for _s in _sents:
                if _re_wb.search(r"\b(?:employed in comparison|used for comparison|for comparison)\b", _s, _re_wb.IGNORECASE):
                    _cmp_parts.append(_s)
                elif _re_wb.search(r"\bcompared (?:with|to)\b", _s, _re_wb.IGNORECASE):
                    _sp = _re_wb.split(r"\bcompared (?:with|to)\b", _s, maxsplit=1, flags=_re_wb.IGNORECASE)
                    _prim_parts.append(_sp[0])
                    if len(_sp) > 1:
                        _cmp_parts.append(_sp[1])
                else:
                    _prim_parts.append(_s)
            _primary_txt = " ".join(_prim_parts)
            _cmp_txt = " ".join(_cmp_parts)
            _models = _extract_tags(_primary_txt, _model_lex) or _extract_tags(_combo, _model_lex)
            _cmp_models = [x for x in _extract_tags(_cmp_txt, _model_lex) if x not in _models and x not in ("Transfer Learning", "Hybrid", "Ensemble")]
            _opts = _extract_tags(_combo, _opt_lex)
            _datasets = _extract_tags(_combo + " " + _clean_sup(_full), _data_lex)
            _ds_bits = list(_datasets[:5])
            if not _ds_bits:
                _mc = _re_wb.search(r"((?:seven|\d+)\s+(?:different\s+)?datasets?[^.,;]{0,55})", _combo, _re_wb.IGNORECASE)
                if _mc:
                    _ds_bits.append(_mc.group(1).strip())
            _parts = []
            if _models:
                _parts.append(" + ".join(_models[:4]))
            if _cmp_models:
                _parts.append("vs. " + ", ".join(_cmp_models[:4]))
            if _opts:
                _parts.append("Setup: " + ", ".join(_opts[:3]))
            if _ds_bits:
                _parts.append("Data: " + ", ".join(_ds_bits))
            return "; ".join(_parts) if _parts else _trim_clause(_combo, 130)

        def _compact_finding(_txt):
            _t = _clean_sup(_txt)
            if not _t or _t.lower().startswith(("not stated", "not reported", "not available", "no directly matching")):
                return ""
            _ds_hits = _re_wb.findall(r"(\d+(?:\.\d+)?%)\s+in\s+(AttGAN|GDWCT|StyleGAN2?|StarGAN|Celeb-DF|FaceForensics\+\+|DFDC)", _t, _re_wb.IGNORECASE)
            if _ds_hits:
                return "Acc -- " + ", ".join(f"{_ds}: {_v}" for _v, _ds in _ds_hits)
            _pairs = (
                ("AUC", r"\bauc\s+(?:of|is|=|:)?\s*(\d+(?:\.\d+)?%?|0\.\d+)"),
                ("EER", r"\b(?:equal error rate\s*\(eer\)|eer)\s+(?:of\s+(?:just\s+)?|is|=|:)?\s*(\d+(?:\.\d+)?%?|0\.\d+)"),
                ("Accuracy", r"\b(?:accuracy(?:\s+rate)?)\s+(?:of|is|=|:|achieved[^0-9]{0,15})?\s*(\d+(?:\.\d+)?%)"),
                ("Accuracy", r"(\d+(?:\.\d+)?%)\s+accuracy"),
                ("Precision", r"\bprecision(?:\s+score)?\s+(?:of|was|is|=|:)?\s*(\d+(?:\.\d+)?%?|0\.\d+)"),
                ("Precision", r"(\d+(?:\.\d+)?%)\s+precision"),
                ("Recall", r"\brecall(?:\s+value)?\s+(?:of|is|=|:)?\s*(\d+(?:\.\d+)?%?|0\.\d+)"),
                ("F1", r"\bf1(?:[- ]score)?\s+(?:has a value of|of|is|=|:)?\s*(\d+(?:\.\d+)?%?|0\.\d+)"),
            )
            _found = []
            _seen_l = set()
            for _lbl, _pat in _pairs:
                if _lbl in _seen_l:
                    continue
                _m = _re_wb.search(_pat, _t, _re_wb.IGNORECASE)
                if _m:
                    _found.append(f"{_lbl}: {_m.group(1)}")
                    _seen_l.add(_lbl)
            if _found:
                _mb = _re_wb.search(r"(beating\s+[^.,;]+(?:\s+by\s+[^.,;]+)?)", _t, _re_wb.IGNORECASE)
                _extra = ""
                if _mb:
                    _bt = _mb.group(1).strip()
                    if len(_bt) > 65:
                        _bt = _bt[:65].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
                    _extra = f" ({_bt})"
                return "; ".join(_found) + _extra
            return _trim_clause(_t, 125)

        _empty_lbl = "Not stated in abstract" if _fast_data else "Not stated in extracted text"
        _lit_sum_rows = []
        if _fast_data:
            for _r in _fast_data["paper_rows"]:
                _st_flag = "Abstract only" if _r["abstract_status"] == "Indexed" else "Unavailable"
                _m_raw = _r.get("Methodology", "")
                _d_raw = _r.get("Datasets", "")
                _o_raw = _r.get("Objectives", "")
                _f_raw = _r.get("Metrics / Findings", "")
                _l_raw = _r.get("Limitations / Gaps", "")
                _lit_sum_rows.append({
                    "Authors": _short_authors(_r.get("authors"), _r.get("year")),
                    "Theme": _clean_sup(_r["title"]),
                    "Method": _compact_method(_m_raw, _d_raw, _r.get("clean_abstract", "")) or _empty_lbl,
                    "Core Contribution": _trim_clause(_o_raw, 120) or _empty_lbl,
                    "Key Finding": _compact_finding(_f_raw) or _empty_lbl,
                    "Limitation": _trim_clause(_l_raw, 120) or _empty_lbl,
                    "Source": _st_flag,
                })
        else:
            for _row, _lr in zip(analysis["comparison"], _lit_rows):
                _pid = str(_row.get("paper_id") or "")
                _p = _paper_by_id.get(_pid, {})
                _m_txt = " ".join(str(_x.get("quote") or "") for _x in (_row.get("Methodology", []) + _row.get("Models", [])))
                _d_txt = " ".join(str(_x.get("quote") or "") for _x in _row.get("Datasets", []))
                _o_txt = " ".join(str(_x.get("quote") or "") for _x in _row.get("Objectives", []))
                _f_txt = " ".join(str(_x.get("quote") or "") for _x in (_row.get("Findings", []) + _row.get("Evaluation metrics", [])))
                _l_txt = " ".join(str(_x.get("quote") or "") for _x in _row.get("Limitations", []))
                _lit_sum_rows.append({
                    "Authors": _short_authors(_p.get("authors"), _p.get("year")),
                    "Theme": _clean_sup(_lr["Theme"]),
                    "Method": _compact_method(_m_txt, _d_txt, _f_txt) or _empty_lbl,
                    "Core Contribution": _trim_clause(_o_txt, 120) or _empty_lbl,
                    "Key Finding": _compact_finding(_f_txt) or _empty_lbl,
                    "Limitation": _trim_clause(_l_txt, 120) or _empty_lbl,
                    "Source": _lr["Source"],
                })

        _lit_sum_df = pd.DataFrame(_lit_sum_rows)
        _lit_sum_csv = _lit_sum_df.to_csv(index=False).encode("utf-8-sig")
        _lit_df = pd.DataFrame(_lit_rows)
        _lit_csv = _lit_df.to_csv(index=False).encode("utf-8-sig")
        draft = analysis["draft"]

        _rtab_lit, _rtab_ev, _rtab_det, _rtab_exp = st.tabs([
            "Literature Table & Gaps",
            "Answer & Evidence",
            "Paper Details & Checks",
            "Report & Downloads",
        ])

        with _rtab_lit:
            st.subheader("Literature Table (Selected Papers)")
            _lit_view = st.radio(
                "Table view",
                ["Compact Summary (Black Book / Paper)", "Verbatim Quotes (Evidence Audit)"],
                horizontal=True,
                key="lit_table_view",
                label_visibility="collapsed",
            )
            st.caption(
                "Formatted deterministically from extracted content ("
                + ("indexed abstracts -- verify final claims on full PDFs" if _fast_data else "retrieved full-text PDFs with abstract fallback")
                + "). Switch to Verbatim Quotes to inspect raw source sentences."
            )
            if _lit_view.startswith("Compact Summary"):
                _th_html = "".join(f"<th>{_html.escape(c)}</th>" for c in _lit_sum_df.columns)
                _col_cls = {
                    "Authors": "col-authors", "Theme": "col-theme", "Method": "col-method",
                    "Key Finding": "col-finding", "Source": "col-source",
                }
                _tr_parts = []
                for _sr in _lit_sum_rows:
                    _tds = []
                    for _col in _lit_sum_df.columns:
                        _val = str(_sr.get(_col) or "")
                        _cls = _col_cls.get(_col, "")
                        if _col == "Source":
                            _bcls = "src-badge pdf" if _val.startswith("Full PDF") else ("src-badge na" if _val == "Unavailable" else "src-badge")
                            _inner = f'<span class="{_bcls}">{_html.escape(_val)}</span>'
                        elif _val.lower().startswith(("not stated", "not reported", "not available")):
                            _inner = f'<span class="muted-cell">{_html.escape(_val)}</span>'
                        else:
                            _inner = _html.escape(_val)
                        _tds.append(f'<td class="{_cls}">{_inner}</td>')
                    _tr_parts.append("<tr>" + "".join(_tds) + "</tr>")
                st.markdown(
                    '<div class="lit-table-wrap"><table class="lit-summary-table">'
                    f'<thead><tr>{_th_html}</tr></thead>'
                    f'<tbody>{"".join(_tr_parts)}</tbody></table></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.dataframe(
                    _lit_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Authors": st.column_config.TextColumn("Authors", width="medium"),
                        "Theme": st.column_config.TextColumn("Theme", width="medium"),
                        "Method": st.column_config.TextColumn("Method", width="large"),
                        "Core Contribution": st.column_config.TextColumn("Core Contribution", width="medium"),
                        "Key Finding": st.column_config.TextColumn("Key Finding", width="large"),
                        "Limitation": st.column_config.TextColumn("Limitation", width="medium"),
                        "Source": st.column_config.TextColumn("Source", width="small"),
                    },
                )
            if _fast_data:
                from src.academic_search import build_fast_analysis_csv_bytes, build_fast_analysis_markdown
                from src.pdf_reports import fast_analysis_pdf
                _fd1, _fd2, _fd3, _fd4 = st.columns(4)
                _fd1.download_button(
                    "Literature Table (CSV)",
                    data=(_lit_sum_csv if _lit_view.startswith("Compact Summary") else _lit_csv),
                    file_name=f"literature_table_{_wb_slug}.csv",
                    mime="text/csv",
                    width="stretch",
                    key="lit_table_csv",
                )
                _fd2.download_button(
                    "Fast Analysis (CSV)",
                    data=build_fast_analysis_csv_bytes(_fast_data),
                    file_name=f"selected_analysis_{_wb_slug}.csv",
                    mime="text/csv",
                    width="stretch",
                    key="fast_dl_csv",
                )
                _fd3.download_button(
                    "Fast Analysis (MD)",
                    data=build_fast_analysis_markdown(analysis["topic"], _fast_data).encode("utf-8"),
                    file_name=f"selected_analysis_{_wb_slug}.md",
                    mime="text/markdown",
                    width="stretch",
                    key="fast_dl_md",
                )
                _fd4.download_button(
                    "Fast Analysis (PDF)",
                    data=fast_analysis_pdf(analysis["topic"], _fast_data),
                    file_name=f"selected_analysis_{_wb_slug}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="fast_dl_pdf",
                )
            else:
                st.download_button(
                    "Download Literature Table (CSV)",
                    data=(_lit_sum_csv if _lit_view.startswith("Compact Summary") else _lit_csv),
                    file_name=f"literature_table_{_wb_slug}.csv",
                    mime="text/csv",
                    key="lit_table_csv",
                )

            st.divider()
            st.subheader("Research Gaps & Future Directions")
            _rendered_any_gap = False
            _seen_gap_quotes = set()
            if _fast_data and _fast_data.get("synthesized_gaps"):
                st.markdown("**Recurring & Benchmarking Gaps Across Selected Papers**")
                for _g in _fast_data["synthesized_gaps"]:
                    _rendered_any_gap = True
                    _is_rep = str(_g.get("kind") or "").lower().startswith(("reporting", "benchmark"))
                    _card_cls = "gap-card gap-reporting" if _is_rep else "gap-card"
                    _pill_cls = "gap-pill amber" if _is_rep else "gap-pill"
                    _seen_gap_quotes.add(_re_wb.sub(r"\s+", " ", str(_g.get("evidence") or "")).strip().lower())
                    st.markdown(
                        f'<div class="{_card_cls}">'
                        f'<div class="gap-card-head"><span class="gap-card-title">{_html.escape(str(_g["theme"]))}</span>'
                        f'<span class="{_pill_cls}">{_html.escape(str(_g["kind"]))} &bull; {_g["count"]}/{_g["total"]} papers</span></div>'
                        f'<div class="gap-card-body">{_html.escape(str(_g["evidence"]))}</div>'
                        f'<div class="gap-card-cite">{_html.escape(str(_g["citations"]))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            elif analysis["gaps"].get("inferred_opportunities"):
                st.markdown("**Recurring Research Challenges (Inferred)**")
                for _opp in analysis["gaps"]["inferred_opportunities"]:
                    _rendered_any_gap = True
                    st.markdown(
                        f'<div class="gap-card">'
                        f'<div class="gap-card-head"><span class="gap-card-title">{_html.escape(str(_opp["theme"]))}</span>'
                        f'<span class="gap-pill">Recurring challenge</span></div>'
                        f'<div class="gap-card-body">{_html.escape(str(_opp["label"]))}</div>'
                        f'<div class="gap-card-cite">{_html.escape(str(_opp["citation"]))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            _exp_gaps = [
                _eg for _eg in analysis["gaps"].get("explicit_gaps", [])
                if _re_wb.sub(r"\s+", " ", str(_eg.get("quote") or "")).strip().lower() not in _seen_gap_quotes
            ]
            if _exp_gaps:
                st.markdown("**Explicit Gap Statements in Retrieved Text**")
                for _eg in _exp_gaps:
                    _rendered_any_gap = True
                    st.markdown(
                        f'<div class="gap-card gap-explicit">'
                        f'<div class="gap-card-head"><span class="gap-pill sky">Explicit gap phrase</span></div>'
                        f'<div class="gap-card-body">&ldquo;{_html.escape(str(_eg["quote"]))}&rdquo;</div>'
                        f'<div class="gap-card-cite">{_html.escape(str(_eg["citation"]))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            _fut_dirs = analysis["gaps"].get("future_directions", [])
            if _fut_dirs:
                st.markdown("**Author-Stated Future Directions**")
                for _fd in _fut_dirs:
                    _rendered_any_gap = True
                    st.markdown(
                        f'<div class="gap-card gap-explicit">'
                        f'<div class="gap-card-head"><span class="gap-pill sky">Future direction</span></div>'
                        f'<div class="gap-card-body">&ldquo;{_html.escape(str(_fd["quote"]))}&rdquo;</div>'
                        f'<div class="gap-card-cite">{_html.escape(str(_fd["citation"]))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            if not _rendered_any_gap:
                st.info("No explicit research-gap statement or multi-paper recurring theme was identified in the extracted text.")

        with _rtab_ev:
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
            if analysis["evidence"]:
                try:
                    from src.citation_validator import validate_citations
                    wb_cv = validate_citations(analysis["answer"], analysis["evidence"])
                    wb_sum = wb_cv["summary"]
                    with st.expander("Citation screening details", expanded=False):
                        w1, w2, w3, w4 = st.columns(4)
                        w1.metric("Citations Checked", wb_sum["citations_checked"])
                        w2.metric("Valid Citations", wb_sum["valid_citations"])
                        w3.metric("Flagged", wb_sum["flagged_citations"])
                        w4.metric("Lexical Supported", f"{wb_sum['lexical_supported_claims']}/{wb_sum['total_claims']}")
                        for issue in wb_cv["issues"][:10]:
                            st.warning(issue)
                        st.caption("Lexical and metadata screening only; not semantic entailment/NLI.")
                except Exception as cv_err:
                    st.caption(f"Citation screening unavailable: {cv_err}")

            st.subheader("Retrieved evidence")
            if analysis["evidence"]:
                for number, item in enumerate(analysis["evidence"], start=1):
                    _ev_ct = item.get("content_type") or item.get("content_status") or "text"
                    _ev_is_abs = str(item.get("page")) == "0" and _ev_ct == "abstract_only"
                    _ev_loc_hdr = "Abstract" if _ev_is_abs else f"Page {item.get('page', '?')}"
                    with st.expander(
                        f"{number}. {item['title']} | {_ev_loc_hdr} | {_ev_ct}",
                        expanded=number == 1,
                    ):
                        st.write(item["text"])
                        location = (
                            "abstract"
                            if _ev_is_abs
                            else (f"p. {item['page']}" if str(item.get("page")).isdigit() else str(item.get("page", "")))
                        )
                        st.caption(
                            f"[{item['paper_id']}, {location}] "
                            f"Chunk: {item.get('chunk_id', 'abstract' if _ev_is_abs else 'not supplied')} | DOI: {item.get('doi') or 'not supplied'}"
                        )
            else:
                st.warning("No evidence was retrieved for this query from the selected records.")


            st.divider()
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


        with _rtab_det:
            st.subheader("Paper-by-Paper Evidence Cards")
            st.caption("Open any paper below to inspect the exact quoted sentences behind the Literature Table.")
            for _row in analysis["comparison"]:
                with st.expander(_row["title"], expanded=False):
                    st.caption(f"{_row['paper_id']} | content: {_row['content_type']}")
                    for _field in fields:
                        st.markdown(f"**{_field}**")
                        if _row[_field]:
                            for _passage in _row[_field]:
                                st.markdown(f'> &ldquo;{_passage["quote"]}&rdquo; {_passage["citation"]}')
                        else:
                            st.caption("No directly matching evidence sentence found.")
            with st.expander("Source availability & extraction status", expanded=False):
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


            st.divider()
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
                draft, claims, analysis["chunks"],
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

        with _rtab_exp:
            st.subheader("Structured Topic Report & Full Exports")
            st.caption(
                "Downloads combine the selected evidence summary, paper-level comparisons, "
                "author-stated gaps and future directions, and a citation-linked outline."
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
            comparison_pdf = comparison_report_pdf(
                analysis["topic"], analysis["papers"], analysis["comparison"], analysis["gaps"],
                report_title="Structured Single-Paper Analysis" if single_paper else "Academic Paper Comparison",
            )
            _ec1, _ec2, _ec3 = st.columns(3)
            _ec1.download_button(
                "Download complete topic research report (Markdown)",
                data=topic_report_markdown,
                file_name="topic_research_report.md",
                mime="text/markdown",
                width="stretch",
                key="download_topic_research_report",
            )
            _ec2.download_button(
                "Download single-paper analysis (PDF)" if single_paper else "Download paper comparison report (PDF)",
                data=comparison_pdf,
                file_name="single_paper_analysis.pdf" if single_paper else "paper_comparison_report.pdf",
                mime="application/pdf",
                width="stretch",
                key="download_comparison_pdf",
            )
            _ec3.download_button(
                "Download comparison evidence (CSV)",
                data=comparison_csv,
                file_name="paper_comparison_evidence.csv",
                mime="text/csv",
                width="stretch",
                key="download_comparison_csv",
            )
            with st.expander("Read the complete topic research report", expanded=False):
                st.markdown(topic_report_markdown)


            st.divider()
            st.subheader("Evidence-based research-paper draft")
            st.warning(
                "This is a structured working draft made from quoted source text. "
                "Unsupported sections are left empty; it is not a finished paper "
                "or a substitute for researcher synthesis."
            )
            with st.expander("Read the evidence-based research-paper draft", expanded=False):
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



with upload_tab:
    # [5TAB_BANNER:upload]
    _render_tab_banner("Uploaded PDFs (Session Only)", "<strong>Use when:</strong> you want to analyze your own PDFs, templates, or guidelines for this session (then chat with them in <b>Research Q&amp;A</b>).", tone="violet")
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
                    "template": template_doc, "headings": headings, "task": upload_task, "question": upload_question.strip(),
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
        uploaded_pdf = comparison_report_pdf(uploaded_analysis.get("question", upload_question), uploaded_analysis["papers"], uploaded_analysis["comparison"], uploaded_analysis["gaps"], report_title=report_title)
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
        draft_refs = uploaded_analysis["draft"].get("references") or []
        if draft_refs:
            st.markdown("### References")
            draft_lines.extend(["## References", ""])
            for ref in draft_refs:
                st.markdown(f"- {ref}")
                draft_lines.append(f"- {ref}")
            draft_lines.append("")
        st.download_button("Download draft (Markdown)", "\n".join(draft_lines), "uploaded_research_draft.md", "text/markdown", key="upload_draft_md")
        from src.pdf_reports import draft_report_pdf
        st.download_button("Download draft (PDF)", draft_report_pdf(uploaded_analysis["draft"]), "uploaded_research_draft.pdf", "application/pdf", key="upload_draft_pdf")
