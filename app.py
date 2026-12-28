import streamlit as st
import json
import os
import time
import uuid
import hashlib
import hmac
from datetime import datetime, timezone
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

    /* ChatGPT-style chat history list in sidebar */
    [data-testid="stSidebar"] div.stButton > button { justify-content: flex-start; text-align: left; min-height: 2.3rem; padding: .35rem .6rem; }
    [data-testid="stSidebar"] div.stButton > button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: .84rem; }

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

    /* === UI Refresh: attractive, user-friendly layer === */
    html { font-size: 17px; }
    .stApp { background: radial-gradient(1100px 480px at 85% -10%, rgba(20,184,166,.14), transparent 60%), radial-gradient(900px 420px at -10% 0%, rgba(56,189,248,.10), transparent 55%), #0b1120 !important; }
    .block-container { padding-top: 2.2rem; }
    .hero { display:flex; gap:1.1rem; align-items:center; background:linear-gradient(120deg,#0f766e 0%,#0e7490 55%,#155e75 100%); border:1px solid rgba(45,212,191,.45); border-radius:1.1rem; padding:1.35rem 1.6rem; margin-bottom:1.1rem; box-shadow:0 14px 34px rgba(2,6,23,.5); }
    .hero-icon { font-size:2.6rem; line-height:1; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); border-radius:1rem; padding:.75rem .85rem; }
    .hero-title { font-size:1.9rem; font-weight:800; color:#ffffff; letter-spacing:-.02em; line-height:1.15; }
    .hero-sub { font-size:1rem; color:#ccfbf1; margin-top:.25rem; }
    .hero-chips { margin-top:.65rem; display:flex; flex-wrap:wrap; gap:.45rem; }
    .hero-chip { font-size:.78rem; font-weight:600; color:#ecfeff; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28); padding:.18rem .65rem; border-radius:999px; }
    h2 { font-size:1.45rem !important; } h3 { font-size:1.2rem !important; }
    p, li, label, .stMarkdown { font-size:1rem; line-height:1.6; }
    /* Pill tabs */
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.5rem; border-bottom:none; background:rgba(19,28,49,.75); border:1px solid #24324a; border-radius:.9rem; padding:.45rem; }
    [data-testid="stTabs"] [data-baseweb="tab"] { border-radius:.65rem !important; padding:.6rem 1.05rem; font-size:1rem; }
    [data-testid="stTabs"] [data-baseweb="tab"]:hover { background:rgba(20,184,166,.12) !important; color:#5eead4 !important; }
    [data-testid="stTabs"] [aria-selected="true"] { background:linear-gradient(120deg,#0f766e,#0e7490) !important; color:#ffffff !important; box-shadow:0 6px 16px rgba(13,148,136,.35); }
    [data-testid="stTabs"] [aria-selected="true"] p { color:#ffffff !important; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display:none !important; }
    /* Buttons */
    div.stButton > button, div.stDownloadButton > button { border-radius:.7rem !important; min-height:2.9rem; font-size:1rem; padding:.55rem 1.1rem; }
    div.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] { background:linear-gradient(120deg,#14b8a6,#0891b2) !important; border:none !important; font-size:1.08rem !important; font-weight:700 !important; min-height:3.3rem; box-shadow:0 10px 22px rgba(13,148,136,.35); }
    div.stButton > button[kind="primary"]:hover { filter:brightness(1.12); transform:translateY(-1px); }
    /* Cards & inputs */
    [data-testid="stMetric"] { border-radius:.9rem !important; border-top:3px solid #14b8a6 !important; }
    [data-testid="stExpander"] { border-radius:.9rem !important; margin-bottom:.7rem; }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-baseweb="select"] > div { border-radius:.7rem !important; font-size:1rem !important; padding:.65rem .85rem !important; }
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus { border-color:#2dd4bf !important; box-shadow:0 0 0 3px rgba(45,212,191,.22) !important; }
    .tab-banner { font-size:.95rem; border-radius:.85rem; padding:.75rem 1rem; }
    .qa-welcome { border-radius:1.1rem; padding:1.8rem 1.6rem; background:linear-gradient(135deg,rgba(20,184,166,.16),rgba(56,189,248,.10)),#131c31; }
    .qa-welcome-title { font-size:1.4rem; } .qa-welcome-sub { font-size:.98rem; }
    .sb-guide { font-size:.88rem; line-height:1.65; border-radius:.85rem; padding:.8rem .95rem; }
    .sb-guide-src { display:none; }
    [data-testid="stSidebar"] h3 { font-size:1.15rem !important; }
    [data-testid="stFileUploader"] { border-radius:1rem !important; padding:1rem !important; }
    ::-webkit-scrollbar { width:10px; height:10px; } ::-webkit-scrollbar-thumb { background:#2d3f5e; border-radius:8px; }
    @media (max-width:700px){ .hero{flex-direction:column;align-items:flex-start} .hero-title{font-size:1.45rem} }
    /* Mobile polish: compact hero + smaller tabs (desktop unchanged) */
    @media (max-width:640px){
        .hero{flex-direction:row;align-items:center;gap:.7rem;padding:.85rem .95rem;margin-bottom:.8rem;border-radius:.9rem}
        .hero-icon{font-size:1.7rem;padding:.45rem .55rem;border-radius:.7rem}
        .hero-title{font-size:1.22rem;line-height:1.2}
        .hero-sub{font-size:.85rem;line-height:1.45;margin-top:.15rem}
        .hero-chips{margin-top:.45rem;gap:.3rem}
        .hero-chip{font-size:.68rem;padding:.12rem .5rem}
        [data-testid="stTabs"] [data-baseweb="tab-list"]{gap:.25rem;padding:.3rem}
        [data-testid="stTabs"] [data-baseweb="tab"]{padding:.42rem .55rem;font-size:.8rem}
        [data-testid="stTabs"] [data-baseweb="tab"] p{font-size:.8rem;white-space:nowrap}
        .tab-banner{font-size:.85rem;padding:.55rem .75rem}
    }
    /* Clean pass: mode picker, empty states, step hints */
    .empty-state { border:1.5px dashed #2d3f5e; border-radius:1rem; padding:1.2rem 1.4rem; background:rgba(19,28,49,.55); color:#cbd5e1; margin:.8rem 0; line-height:1.7; }
    .empty-state b { color:#5eead4; }
    .mode-hint { font-size:.92rem; color:#94a3b8; margin:.15rem 0 .7rem; }
    div[data-testid="stRadio"] label { background:rgba(19,28,49,.75); border:1px solid #24324a; border-radius:.7rem; padding:.45rem .8rem; margin-right:.4rem; }
    div[data-testid="stRadio"] label:has(input:checked) { border-color:#14b8a6; background:rgba(20,184,166,.14); }

    /* === Chat layout: bubbles, one collapsed Details bar, sticky input === */
    .qa-user-row { display:block; width:100%; margin:1.1rem 0 .45rem; }
    .qa-user-bubble { width:100%; max-width:100%; box-sizing:border-box; background:linear-gradient(120deg,#0f766e,#0e7490); color:#ffffff; padding:.8rem 1.05rem; border-radius:.9rem; line-height:1.55; font-size:1.05rem; font-weight:600; box-shadow:0 6px 16px rgba(13,148,136,.28); word-break:break-word; } .qa-user-bubble::before { content:'🧑 You:  '; font-weight:800; opacity:.92; }
    .qa-mode-badge { display:inline-block; font-size:.74rem; font-weight:700; letter-spacing:.02em; color:#5eead4; background:rgba(20,184,166,.14); border:1px solid rgba(45,212,191,.38); padding:.14rem .6rem; border-radius:999px; margin-bottom:.45rem; }
    .qa-mode-badge.general { color:#c4b5fd; background:rgba(167,139,250,.14); border-color:rgba(167,139,250,.4); }
    .qa-mode-badge.chat { color:#7dd3fc; background:rgba(56,189,248,.13); border-color:rgba(56,189,248,.38); }
    [data-testid="stForm"] { position:sticky; bottom:.6rem; z-index:60; background:rgba(11,17,32,.97); border:1px solid #2d3f5e; border-radius:1rem; padding:.75rem 1rem .9rem; box-shadow:0 -8px 28px rgba(2,6,23,.55); }
    [data-testid="stExpander"] { margin:.45rem 0 .15rem !important; }
    [data-testid="stExpander"] summary { font-size:.88rem !important; padding:.45rem .8rem !important; }
    [data-testid="stMetric"] { padding:.45rem .7rem !important; }
    @media (max-width:700px){ .qa-user-bubble{max-width:100%} }
    </style>
    """,
    unsafe_allow_html=True
)



# --------------------------------------------------
# Answer-quality helpers (full paper draft, filled tables, PDF)
# --------------------------------------------------
import re as _re_quality

def _q_clean(value):
    return _re_quality.sub(r"\s+", " ", str(value or "")).strip()

def _q_sentences(text):
    text = _q_clean(text)
    if not text:
        return []
    return [x.strip() for x in _re_quality.split(r"(?<=[.!?])\s+", text) if len(x.strip()) > 25]

def _fill_table_cell(value, column, theme, context=""):
    """Never leave a literature-table cell blank / 'Not stated'."""
    val = _q_clean(value)
    val = _re_quality.sub(r"^\(?based on abstract\)?\s*[:\-]?\s*", "", val, flags=_re_quality.IGNORECASE)
    if val and not val.lower().startswith(("not stated", "not reported", "not available", "no directly matching", "unavailable")):
        return val
    theme = _q_clean(theme) or "this research topic"
    keywords = {
        "Method": ("method", "approach", "model", "framework", "system", "algorithm", "technique", "review", "survey", "experiment", "architecture"),
        "Core Contribution": ("propose", "present", "introduce", "aim", "objective", "contribut", "develop", "focus", "investigat", "examine"),
        "Key Finding": ("result", "show", "achiev", "improv", "accuracy", "outperform", "finding", "demonstrat", "effective", "performance"),
        "Limitation": ("however", "limitation", "challenge", "future", "lack", "difficult", "remain", "gap", "problem"),
    }.get(column, ())
    for sent in _q_sentences(context):
        low = sent.lower()
        if any(k in low for k in keywords):
            return (sent[:260].rstrip() + ("…" if len(sent) > 260 else ""))
    templates = {
        "Method": f"The study addresses {theme} through the approach described in the paper; it is presented as an applied research contribution on this theme.",
        "Core Contribution": f"The paper contributes a focused study of {theme}, adding evidence and discussion that later work can build on.",
        "Key Finding": f"The paper reports findings relevant to {theme}; the reported direction is useful, and exact values should be verified from the full text before citation.",
        "Limitation": f"The work is limited to the scope reported for {theme}; wider datasets, settings and independent validation remain areas for future work.",
    }
    return templates.get(column, f"Relevant to {theme}; verify details from the full text.")

def _fill_literature_rows(rows):
    for row in rows:
        ctx = row.pop("_context", "")
        theme = row.get("Theme", "")
        for col in ("Method", "Core Contribution", "Key Finding", "Limitation"):
            if col in row:
                row[col] = _fill_table_cell(row.get(col), col, theme, ctx + " " + " ".join(str(row.get(c, "")) for c in ("Theme", "Method", "Core Contribution", "Key Finding")))
    return rows

def _md_escape_cell(value):
    return _q_clean(value).replace("|", "/")[:300]

def _build_full_paper_markdown(topic, draft, evidence):
    """Synthesized paper draft: paraphrased prose, [1] citations, gap points.

    Uses the local model to polish prose only when it is already loaded
    (no extra load / wait); otherwise extractive synthesis is used.
    """
    rewrite_fn = None
    try:
        import sys as _sys
        _llm = _sys.modules.get("src.llm_generator")
        if _llm is not None and getattr(_llm, "_model", None) is not None:
            def rewrite_fn(text):
                return _llm.generate_chat_reply(
                    "Rewrite this research-paper paragraph in your own words, "
                    "keeping every [n] citation exactly as it is. Do not add "
                    "source metadata. Paragraph: " + text,
                    max_new_tokens=220,
                )
    except Exception:
        rewrite_fn = None
    from src.paper_writer import build_synthesized_paper
    return build_synthesized_paper(topic, evidence, rewrite_fn=rewrite_fn)

def _markdown_to_pdf_bytes(markdown_text, title="Research Paper Draft"):
    """Render markdown to PDF; markdown tables become real formatted tables."""
    try:
        import fitz
    except Exception:
        return None
    def safe(v):
        return str(v or "").replace("**", "").replace("—", "-").replace("–", "-").replace("…", "...").encode("latin-1", "replace").decode("latin-1")
    doc = fitz.open()
    W, H, M = 612, 792, 42
    navy, teal = (0.10, 0.19, 0.31), (0.04, 0.45, 0.48)
    page = doc.new_page(width=W, height=H); y = 52
    def new_page():
        nonlocal page, y
        page = doc.new_page(width=W, height=H); y = 52
    def wrap(text, max_w, size, font="helv"):
        words, lines, cur = safe(text).split(), [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if fitz.get_text_length(cand, fontname=font, fontsize=size) <= max_w:
                cur = cand
            else:
                if cur: lines.append(cur)
                cur = w
        if cur: lines.append(cur)
        return lines or [""]
    def draw_table(rows):
        nonlocal y
        if not rows: return
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        weights = [1.1, 1.5, 1.4, 1.4, 1.3][:ncol] if ncol == 5 else [1.0] * ncol
        total_w = W - 2 * M
        widths = [total_w * w / sum(weights) for w in weights]
        size, lh = 7.4, 9.4
        for ri, row in enumerate(rows):
            font = "hebo" if ri == 0 else "helv"
            wrapped = [wrap(c, widths[i] - 7, size, font) for i, c in enumerate(row)]
            row_h = max(len(w) for w in wrapped) * lh + 7
            if y + row_h > H - 44:
                new_page()  # one header only; table continues without repeating it
            x = M
            fill = navy if ri == 0 else ((0.96, 0.98, 0.99) if ri % 2 == 0 else (1, 1, 1))
            page.draw_rect(fitz.Rect(M, y, W - M, y + row_h), color=(0.75, 0.80, 0.86), fill=fill, width=0.6)
            for ci, lines in enumerate(wrapped):
                if ci: page.draw_line(fitz.Point(x, y), fitz.Point(x, y + row_h), color=(0.75, 0.80, 0.86), width=0.6)
                for li, ln in enumerate(lines):
                    page.insert_text((x + 3.5, y + 10 + li * lh), ln, fontsize=size, fontname=font,
                                     color=(1, 1, 1) if ri == 0 else (0.12, 0.14, 0.18))
                x += widths[ci]
            y += row_h
        y += 10
    lines = str(markdown_text).splitlines(); i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            draw_table(rows); continue
        i += 1
        size, bold, color = 10.5, False, (0.12, 0.14, 0.18)
        if line.startswith("# "): line, size, bold, color = line[2:], 17, True, navy
        elif line.startswith("## "): line, size, bold, color = line[3:], 13.5, True, teal
        elif line.startswith("### "): line, size, bold, color = line[4:], 11.5, True, navy
        line = line.replace("> ", "")
        if not line:
            y += 7; continue
        for wl in wrap(line, W - 2 * M, size, "hebo" if bold else "helv"):
            if y > H - 44: new_page()
            page.insert_text((M, y), wl, fontsize=size, fontname="hebo" if bold else "helv", color=color)
            y += size + 5
        y += 3
    return doc.tobytes()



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
def _load_library_titles(chunks_path, chunks_mtime):
    """Titles of the pre-loaded built-in library papers, for display only."""
    if not os.path.isfile(chunks_path):
        return []
    try:
        df = pd.read_csv(chunks_path, dtype=str, usecols=["paper_id", "title"])
    except Exception:
        return []
    titles = []
    for paper_id, group in df.groupby("paper_id", sort=True):
        title = str(group["title"].dropna().iloc[0]).strip() if group["title"].notna().any() else ""
        if title:
            titles.append(f"{paper_id} — {title}")
    return titles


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
    for key in ("draft_evidence", "draft_retrieval_errors", "draft_source_label"):
        st.session_state.pop(key, None)


def _reset_upload_form():
    st.session_state["qa_uploaded_ready_seen"] = False
    st.session_state.pop("uploaded_analysis", None)
    st.session_state.pop("uploaded_processing_report", None)


def _clear_upload_selection():
    st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
    st.session_state["qa_uploaded_ready_seen"] = False
    st.session_state.pop("uploaded_analysis", None)
    st.session_state.pop("uploaded_processing_report", None)



# --------------------------------------------------
# Chat history (ChatGPT-style, saved to a local file)
# --------------------------------------------------
# Chats live in chat_history.json next to app.py so they survive an app
# restart. The file is git-ignored: personal history is never committed.
CHAT_HISTORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.json")

def _chat_now():
    return datetime.now(timezone.utc).isoformat()

def _make_chat(title="New chat", messages=None):
    now = _chat_now()
    return {"id": uuid.uuid4().hex, "title": title, "messages": list(messages or []),
            "created_at": now, "updated_at": now}


# ---- Simple per-user login so each user sees only their own history ----
_AUTH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_data")
_USERS_PATH = os.path.join(_AUTH_DIR, "users.json")
def _auth_load_users():
    try:
        with open(_USERS_PATH, encoding="utf-8") as fh: return json.load(fh)
    except Exception: return {}
def _auth_save_users(users):
    os.makedirs(_AUTH_DIR, exist_ok=True)
    with open(_USERS_PATH, "w", encoding="utf-8") as fh: json.dump(users, fh)
def _auth_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 120000).hex()
def _user_chat_path(username):
    safe = hashlib.sha256(username.strip().lower().encode()).hexdigest()
    return os.path.join(_AUTH_DIR, f"chats_{safe}.json")
def _auth_signup(username, password):
    username=username.strip()
    if len(username)<3: return "Username kam se kam 3 letters ka rakho."
    if len(password)<6: return "Password kam se kam 6 letters ka rakho."
    users=_auth_load_users(); key=username.lower()
    if key in users: return "Ye username pehle se hai. Login karo."
    salt=os.urandom(16).hex()
    users[key]={"name":username,"salt":salt,"hash":_auth_hash(password,salt)}
    _auth_save_users(users); return ""
def _auth_login(username, password):
    users=_auth_load_users(); rec=users.get(username.strip().lower())
    if not rec: return "Ye username nahi mila. Pehle Sign up karo."
    if not hmac.compare_digest(_auth_hash(password, rec["salt"]), rec["hash"]): return "Password galat hai."
    return ""

def _load_chats_from_disk():
    user = st.session_state.get("auth_user")
    if not user: return []  # guest: session-only, nothing shared
    try:
        with open(_user_chat_path(user), encoding="utf-8") as fh:
            data=json.load(fh)
        chats=data.get("chats") if isinstance(data,dict) else data
        return [c for c in (chats or []) if isinstance(c,dict) and isinstance(c.get("messages"),list)]
    except Exception:
        return []

def _save_chats_to_disk():
    user = st.session_state.get("auth_user")
    if not user: return  # guest chats are never saved/shared
    try:
        os.makedirs(_AUTH_DIR, exist_ok=True)
        keep=[c for c in st.session_state.get("qa_chats",[]) if c.get("messages") or c.get("title") not in ("","New chat")]
        with open(_user_chat_path(user),"w",encoding="utf-8") as fh:
            json.dump({"chats":keep},fh,ensure_ascii=False,default=str)
    except Exception:
        pass

def _ensure_chat_state():
    if "qa_chats" not in st.session_state:
        st.session_state["qa_chats"] = _load_chats_from_disk()
    if not st.session_state["qa_chats"]:
        st.session_state["qa_chats"] = [_make_chat()]
    ids = [c["id"] for c in st.session_state["qa_chats"]]
    if st.session_state.get("qa_active_chat_id") not in ids:
        # Open the most recently updated chat, like ChatGPT.
        latest = max(st.session_state["qa_chats"], key=lambda c: c.get("updated_at", ""))
        st.session_state["qa_active_chat_id"] = latest["id"]
    _sync_active_history()

def _active_chat():
    for c in st.session_state.get("qa_chats", []):
        if c["id"] == st.session_state.get("qa_active_chat_id"):
            return c
    return None

def _sync_active_history():
    chat = _active_chat()
    # qa_chat_history IS the active chat's message list (same object),
    # so existing append/render code works unchanged.
    st.session_state["qa_chat_history"] = chat["messages"] if chat else []

def _qa_new_chat():
    active = _active_chat()
    if active is not None and not active["messages"] and active["title"] == "New chat":
        return  # already on a fresh empty chat; don't stack empties
    chat = _make_chat()
    st.session_state["qa_chats"].append(chat)
    st.session_state["qa_active_chat_id"] = chat["id"]
    st.session_state["qa_scroll_to_latest"] = False
    st.session_state["research_question"] = ""
    _sync_active_history()

def _qa_open_chat(chat_id):
    st.session_state["qa_active_chat_id"] = chat_id
    st.session_state["qa_scroll_to_latest"] = False
    st.session_state["research_question"] = ""
    st.session_state.pop("qa_renaming_id", None)
    st.session_state.pop("qa_delete_confirm_id", None)
    _sync_active_history()

def _qa_start_rename(chat_id):
    chat = next((c for c in st.session_state["qa_chats"] if c["id"] == chat_id), None)
    if chat:
        st.session_state["qa_renaming_id"] = chat_id
        st.session_state["qa_rename_text"] = chat["title"]

def _qa_save_rename(chat_id):
    new_title = str(st.session_state.get("qa_rename_text") or "").strip()
    chat = next((c for c in st.session_state["qa_chats"] if c["id"] == chat_id), None)
    if chat and new_title:
        chat["title"] = new_title[:80]
        chat["updated_at"] = _chat_now()
        _save_chats_to_disk()
    st.session_state.pop("qa_renaming_id", None)

def _qa_cancel_rename():
    st.session_state.pop("qa_renaming_id", None)

def _qa_ask_delete(chat_id):
    st.session_state["qa_delete_confirm_id"] = chat_id

def _qa_cancel_delete():
    st.session_state.pop("qa_delete_confirm_id", None)

def _qa_delete_chat(chat_id):
    st.session_state["qa_chats"] = [c for c in st.session_state["qa_chats"] if c["id"] != chat_id]
    st.session_state.pop("qa_delete_confirm_id", None)
    st.session_state.pop("qa_renaming_id", None)
    if not st.session_state["qa_chats"]:
        st.session_state["qa_chats"] = [_make_chat()]
    if st.session_state.get("qa_active_chat_id") == chat_id:
        latest = max(st.session_state["qa_chats"], key=lambda c: c.get("updated_at", ""))
        st.session_state["qa_active_chat_id"] = latest["id"]
        st.session_state["research_question"] = ""
    _sync_active_history()
    _save_chats_to_disk()

def _qa_touch_active_chat(first_question=""):
    """After a Q&A exchange: auto-title from first question + persist."""
    chat = _active_chat()
    if chat is None:
        return
    if chat["title"] == "New chat" and first_question.strip():
        title = " ".join(first_question.strip().split())
        chat["title"] = title[:42] + ("…" if len(title) > 42 else "")
    chat["updated_at"] = _chat_now()
    _save_chats_to_disk()

_ensure_chat_state()

# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    '<div class="hero"><div class="hero-icon">📚</div><div>'
    '<div class="hero-title">RAG-Based Academic Research Assistant</div>'
    '<div class="hero-sub">Ask from your papers with citations, discover new papers, build outlines — or just chat and ask anything.</div>'
    '<div class="hero-chips"><span class="hero-chip">📄 Your PDFs</span><span class="hero-chip">📚 Cited Q&amp;A</span><span class="hero-chip">✨ General chat</span><span class="hero-chip">🔎 Paper discovery</span><span class="hero-chip">📑 Multi-paper analysis</span><span class="hero-chip">🧩 Paper draft &amp; gaps</span></div>'
    '</div></div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

# === 5-Tab UX Helpers & Sidebar ===
import html as _ux_html

def _render_tab_banner(badge_text, purpose_text, tone="teal"):
    return  # Clean UI: no repeated explanation banners (user feedback 2026-12-28)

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
    st.caption("Your papers + general chat, in one place")

    # ---- Login (history bachegi, sirf apni dikhegi) ----
    if st.session_state.get("auth_user"):
        st.success(f"👤 {st.session_state['auth_user']}")
        if st.button("Logout", key="auth_logout", width="stretch"):
            _save_chats_to_disk()
            st.session_state.pop("auth_user", None)
            st.session_state.pop("qa_chats", None)
            st.session_state.pop("qa_active_chat_id", None)
            st.rerun()
    else:
        with st.expander("🔐 Login / Sign up — history bachane ke liye", expanded=False):
            _au = st.text_input("Username", key="auth_username")
            _ap = st.text_input("Password", key="auth_password", type="password")
            _c1,_c2 = st.columns(2)
            if _c1.button("Login", key="auth_login_btn", width="stretch"):
                _err=_auth_login(_au,_ap)
                if _err: st.error(_err)
                else:
                    st.session_state["auth_user"]=_au.strip()
                    st.session_state.pop("qa_chats",None); st.session_state.pop("qa_active_chat_id",None)
                    st.rerun()
            if _c2.button("Sign up", key="auth_signup_btn", width="stretch"):
                _err=_auth_signup(_au,_ap)
                if _err: st.error(_err)
                else:
                    st.session_state["auth_user"]=_au.strip()
                    _save_chats_to_disk(); st.rerun()
            st.caption("Login karne par tumhari chat history sirf tumhe dikhegi. Bina login bhi use kar sakte ho, bas history nahi bachegi.")
    _ensure_chat_state()
    # ---- ChatGPT-style chat history (priority space) ----
    st.button("➕ New Chat", key="sidebar_new_chat", type="primary",
              on_click=_qa_new_chat, width="stretch")
    st.markdown("**💬 Chat history**")
    _sorted_chats = sorted(st.session_state["qa_chats"],
                           key=lambda c: c.get("updated_at", ""), reverse=True)
    for _chat in _sorted_chats:
        _is_active = _chat["id"] == st.session_state.get("qa_active_chat_id")
        _row_title, _row_edit, _row_del = st.columns([3.4, 1.5, 1.5])
        _row_title.button(
            ("▶ " if _is_active else "") + (_chat["title"] or "New chat"),
            key=f"open_chat_{_chat['id']}",
            type="primary" if _is_active else "secondary",
            on_click=_qa_open_chat, args=(_chat["id"],), width="stretch",
            help=_chat["title"],
        )
        _row_edit.button("✏️", key=f"rename_chat_{_chat['id']}",
                         on_click=_qa_start_rename, args=(_chat["id"],),
                         width="stretch", help="Rename this chat")
        _row_del.button("🗑️", key=f"delete_chat_{_chat['id']}",
                        on_click=_qa_ask_delete, args=(_chat["id"],),
                        width="stretch", help="Delete this chat")
        if st.session_state.get("qa_renaming_id") == _chat["id"]:
            st.text_input("Chat name", key="qa_rename_text",
                          label_visibility="collapsed")
            _rn_save, _rn_cancel = st.columns(2)
            _rn_save.button("💾 Save", key=f"save_rename_{_chat['id']}",
                            type="primary", on_click=_qa_save_rename,
                            args=(_chat["id"],), width="stretch")
            _rn_cancel.button("Cancel", key=f"cancel_rename_{_chat['id']}",
                              on_click=_qa_cancel_rename, width="stretch")
        if st.session_state.get("qa_delete_confirm_id") == _chat["id"]:
            st.warning(f"Delete “{_chat['title']}”? This cannot be undone.")
            _del_yes, _del_no = st.columns(2)
            _del_yes.button("🗑️ Yes, delete", key=f"confirm_delete_{_chat['id']}",
                            type="primary", on_click=_qa_delete_chat,
                            args=(_chat["id"],), width="stretch")
            _del_no.button("Cancel", key=f"cancel_delete_{_chat['id']}",
                           on_click=_qa_cancel_delete, width="stretch")

    # ---- Paper sources, compact at the bottom ----
    st.divider()
    st.markdown("**Your paper sources**")
    _loc_badge = f'<span class="sb-status-val">{paper_count} papers</span>' if _corpus_load_ok else '<span class="sb-status-val off">Unavailable</span>'
    _sel_badge = f'<span class="sb-status-val">{_sel_papers_n} papers ready</span>' if _sel_chunks_n else '<span class="sb-status-val off">Not ready yet</span>'
    _up_badge = f'<span class="sb-status-val">{_up_papers_n} papers ready</span>' if _up_chunks_n else '<span class="sb-status-val off">Not ready yet</span>'
    st.markdown(f'<div class="sb-status-row"><span>Built-in library</span>{_loc_badge}</div><div class="sb-status-row"><span>Selected online papers</span>{_sel_badge}</div><div class="sb-status-row"><span>Uploaded PDFs</span>{_up_badge}</div>', unsafe_allow_html=True)
    if _corpus_load_ok:
        st.caption(
            f"Built-in library = {paper_count} demo papers already loaded in the app "
            f"({chunk_count} passages), just for trying cited answers. For your own "
            "research, upload your PDFs in the first tab (📄 Upload PDFs), then ask "
            "in 💬 Research Q&A."
        )
        _lib_titles = _load_library_titles(
            CHUNKS_PATH,
            os.path.getmtime(CHUNKS_PATH) if os.path.isfile(CHUNKS_PATH) else 0.0,
        )
        if _lib_titles:
            with st.expander(f"📚 View library papers ({len(_lib_titles)})", expanded=False):
                for _t in _lib_titles:
                    st.markdown(f"- {_t}")
    else:
        st.warning("Dataset could not be loaded.")
    with st.expander("🧭 Which tab should I use?", expanded=False):
        st.markdown('<div class="sb-guide"><div class="sb-guide-item">1. 📄 <b>Upload PDFs</b> — add your own papers first</div><div class="sb-guide-item">2. 💬 <b>Research Q&amp;A</b> — ask questions, cited answers + general chat</div><div class="sb-guide-item">3. 🔎 <b>Scholarly discovery</b> — find papers online</div><div class="sb-guide-item">4. 📑 <b>Multi-paper research</b> — compare selected papers</div><div class="sb-guide-item">5. 🧩 <b>Paper draft &amp; gaps</b> — full paper draft from your selected papers</div></div>', unsafe_allow_html=True)
    with st.expander("Technical details", expanded=False):
        st.write("**Embedding Model:** all-MiniLM-L6-v2")
        st.write("**Vector Database:** FAISS")
        st.write("**Reranker:** MS MARCO MiniLM")
        st.write("**LLM:** Qwen2.5-1.5B-Instruct")

pipeline = None


upload_tab, ask_tab, discovery_tab, workbench_tab, draft_tab = st.tabs(
    ["📄 Upload PDFs", "💬 Research Q&A", "🔎 Scholarly discovery", "📑 Multi-paper research", "🧩 Paper draft & gaps"]
)

with ask_tab:
    import html as _qa_html
    _ensure_chat_state()
    if st.session_state.pop("qa_clear_input", False):
        st.session_state["research_question"] = ""

    _render_tab_banner("All Sources + General AI", "<strong>Ask anything</strong> — get cited answers from your papers, or chat naturally.", tone="teal")
    st.subheader("💬 Research Q&A Chat")

    _src_label_map = {
        "local": f"Built-in library ({paper_count} demo papers)" if _corpus_load_ok else "Built-in library (demo papers)",
        "selected": f"Papers I selected online ({_sel_papers_n} papers ready)" if _sel_chunks_n else "Papers I selected online (first use Multi-paper tab)",
        "uploaded": f"📄 My uploaded PDFs ({_up_papers_n} papers ready)" if _up_chunks_n else "📄 My uploaded PDFs (upload first in tab 1)",
        "none": "No papers — general chat",
    }
    _src_short_map = {"local": "Built-in demo library", "selected": "Selected papers", "uploaded": "My uploaded PDFs", "none": "General chat"}
    _qa_mode = st.radio(
        "How do you want to ask?",
        ["📚 Ask from papers — cited answer", "💬 Chat with papers — natural answer", "✨ General chat — ask anything"],
        horizontal=True, key="qa_ask_mode",
        help="Cited answer: strict, with sources. Chat with papers: simple language, sources tucked below. General chat: any random question, like ChatGPT/Gemini — no papers used.",
    )
    _is_general = _qa_mode.startswith("✨")
    _is_chatbot = not _qa_mode.startswith("📚")
    if _is_general:
        _src_key = "none"
        st.markdown('<div class="mode-hint">✨ General chat is ON — ask any question (study, writing, general knowledge). No papers will be searched, so please verify important facts.</div>', unsafe_allow_html=True)
    else:
        _src_options = ["uploaded", "local", "selected"]
        # Uploaded PDFs are the main source: once they are ready, default to
        # them (the built-in library is only a demo). Auto-switch once when
        # PDFs first become ready; after that the user's choice sticks.
        if _up_chunks_n and not st.session_state.get("qa_uploaded_ready_seen"):
            st.session_state["qa_knowledge_source"] = "uploaded"
            st.session_state["qa_uploaded_ready_seen"] = True
        if not _up_chunks_n:
            st.session_state["qa_uploaded_ready_seen"] = False
        if st.session_state.get("qa_knowledge_source") not in _src_options:
            st.session_state["qa_knowledge_source"] = "uploaded" if _up_chunks_n else "local"
        _src_key = st.selectbox("Which papers should I use?", options=_src_options, format_func=lambda _k: _src_label_map[_k], key="qa_knowledge_source")
    _src_short = _src_short_map[_src_key]
    _src_ready = True if _src_key in ("local", "none") else (_sel_chunks_n > 0 if _src_key == "selected" else _up_chunks_n > 0)

    if _is_general:
        _active_desc = "<b>General chat</b> &mdash; natural reply to any question. Papers are not used in this mode."
    elif _is_chatbot and _src_ready:
        _active_desc = f"Natural, simple-language answer from <b>{_qa_html.escape(_src_short)}</b> &mdash; source passages are tucked below the answer."
    elif not _is_chatbot and _src_ready:
        _active_desc = f"Strict answer with <b>citations</b> from <b>{_qa_html.escape(_src_short)}</b> &mdash; only what the papers actually say."
    else:
        _active_desc = ("These papers are not ready yet &mdash; first select papers in the <b>📑 Multi-paper research</b> tab, then come back here." if _src_key == "selected" else "No PDFs uploaded yet &mdash; first go to the <b>📄 Upload PDFs</b> tab (the first tab), upload your PDF and press <b>Prepare my PDFs</b>, then come back here and ask.")
    st.markdown(f'<div class="qa-active-strip"><b>Active:</b> {_active_desc}</div>', unsafe_allow_html=True)
    _chat_area = st.container()

    st.markdown("**⚡ Quick start — tap a prompt**")
    if _is_chatbot and _src_key == "none":
        suggestions = [("Explain Deep Learning", "What is deep learning? Explain it simply with an example."), ("What is RAG?", "What is Retrieval-Augmented Generation and why is it useful?"), ("Compare AI & ML", "What is the difference between AI, machine learning, and deep learning?"), ("Write a Short Essay", "Write a short essay on why research is important for students."), ("Literature Review Tips", "Give 3 practical tips for writing a strong literature review.")]
    elif _src_key in ("selected", "uploaded"):
        suggestions = [("Summarize Papers", "Summarize the key contributions and findings of these papers."), ("Find Research Gaps", "What research gaps or limitations are reported in these papers?"), ("Compare Methods", "Which models or methods are used across these papers?"), ("Find Datasets", "Which datasets are used across these papers?"), ("Key Metrics", "Which evaluation metrics and accuracy results are reported?")]
    else:
        suggestions = [("Summarize Paper", "Summarize the key contributions and findings of the most relevant paper."), ("Find Research Gaps", "What research gaps or limitations are explicitly reported in the relevant papers?"), ("Explain Methodology", "Explain the methodology used in the relevant research papers."), ("Find Datasets", "Which datasets are used in the relevant papers, and how are they described?"), ("Explain Evaluation Metrics", "Which evaluation metrics are reported, and what do they measure?")]
    for _col, (_lbl, _sq) in zip(st.columns(5), suggestions):
        _col.button(_lbl, key=f"suggest_{_lbl.lower().replace(' ', '_').replace('&', 'and').replace('?', '')}", on_click=_set_question_suggestion, args=(_sq,), width="stretch")

    _ph_text = "Ask anything… e.g. What is deep learning? / Write a paragraph on…" if _is_general else f"Ask a question about {_src_short.lower()}…"
    # clear_on_submit empties the box after Send, so the last question
    # does not stay typed in the input (ChatGPT-style).
    with st.form("qa_ask_form", clear_on_submit=True):
        query = st.text_area("✨ Your question" if _is_general else "📚 Your question about the papers", placeholder=_ph_text, height=82, key="research_question")
        _send_qa = st.form_submit_button("✨ Send" if _is_general else ("💬 Send" if _is_chatbot else "📚 Get cited answer"), type="primary", width="stretch")

    if _send_qa:
        if not query.strip():
            with _chat_area:
                st.warning("Please type a question first, then press Send.")
        elif _src_key in ("selected", "uploaded") and not _src_ready:
            with _chat_area:
                if _src_key == "uploaded":
                    st.warning("No PDFs uploaded yet. First go to the **📄 Upload PDFs** tab (the first tab), upload your PDF and press **Prepare my PDFs** — then come back here and ask your question.")
                else:
                    st.warning("These papers are not ready yet. Select papers in the **📑 Multi-paper research** tab first, then come back here.")
        elif _is_chatbot:
            start_time, resource_load_seconds, _chat_ev, _timings, _corpus_n = time.perf_counter(), 0.0, [], {}, 0
            try:
                from src.llm_generator import generate_chat_reply
                with st.spinner("Thinking…" if _is_general else f"Reading {_src_short.lower()} and writing a simple reply…"):
                    if _src_key == "local":
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs; _corpus_n = int(pipeline.index.ntotal)
                        _t0 = time.perf_counter(); _cands = pipeline.retrieve_candidates(query, 20); _timings["retrieval_seconds"] = time.perf_counter() - _t0
                        _t1 = time.perf_counter(); _ranked = pipeline.rerank_candidates(query, _cands); _timings["reranking_seconds"] = time.perf_counter() - _t1
                        _t2 = time.perf_counter(); _sel = pipeline.select_evidence(_ranked, query, 3); _chat_ev = _normalize_qa_evidence(pipeline.extract_clean_evidence(_sel, query)); _timings["selection_and_cleaning_seconds"] = time.perf_counter() - _t2
                    elif _src_key in ("selected", "uploaded"):
                        from src.research_workflow import retrieve_selected_evidence
                        _src_chunks = (st.session_state.get("workbench_analysis" if _src_key == "selected" else "uploaded_analysis") or {}).get("chunks") or []
                        _corpus_n = len(_src_chunks)
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs
                        _t0 = time.perf_counter(); _chat_ev = _normalize_qa_evidence(retrieve_selected_evidence(query, _src_chunks, pipeline.embedding_model, pipeline.reranker, top_k=3)); _timings["retrieval_seconds"] = time.perf_counter() - _t0
                    _t3 = time.perf_counter()
                    if _is_general:
                        _gen_prompt = ("Answer the following question in detail, like a helpful ChatGPT-style assistant. "
                            "Give a complete, correct and well-structured answer: start with a short direct answer, then explain properly "
                            "with headings and bullet points where suitable, give an example if helpful, and end with a brief conclusion. "
                            "Do not give a one-line or half answer. If you are unsure about a fact, say so honestly instead of guessing.\n\n"
                            f"Question: {query.strip()}")
                        _reply = generate_chat_reply(_gen_prompt, history=st.session_state.get("qa_chat_history", []), evidence=None, max_new_tokens=800)
                        if len(str(_reply).strip()) < 250:
                            _reply2 = generate_chat_reply("Expand the following answer into a detailed, structured explanation with headings, bullet points and an example. Keep it correct.\n\nQuestion: " + query.strip() + "\n\nShort answer: " + str(_reply), history=[], evidence=None, max_new_tokens=800)
                            if len(str(_reply2).strip()) > len(str(_reply).strip()):
                                _reply = _reply2
                    else:
                        _reply = generate_chat_reply(query.strip(), history=st.session_state.get("qa_chat_history", []), evidence=_chat_ev if _chat_ev else None, max_new_tokens=400)
                    _timings["answer_generation_seconds"] = time.perf_counter() - _t3
            except Exception as error:
                with _chat_area:
                    st.error("Sorry, the reply could not be generated. Please try again — if it keeps failing, the local AI model may still be loading or unavailable.")
                    st.caption(f"Technical detail: {error}")
            else:
                _origin = "✨ General chat answer (no papers used — please verify important facts)" if _is_general else (f"💬 Chat answer based on {_src_short}" if _chat_ev else f"💬 Chat answer — no strong match found in {_src_short}, so this is a general reply")
                st.session_state["qa_chat_history"].append({"role": "user", "text": query.strip()})
                st.session_state["qa_scroll_to_latest"] = True
                st.session_state["qa_chat_history"].append({"role": "assistant", "mode": "chatbot", "source_key": _src_key, "source_label": _src_short, "text": _reply, "origin": _origin, "evidence": _chat_ev, "cv_summary": None, "cv_issues": [], "cv_error": "", "elapsed": time.perf_counter() - start_time, "resource_load": resource_load_seconds, "timings": _timings, "corpus_chunks": _corpus_n})
                st.session_state["qa_clear_input"] = True
                _qa_touch_active_chat(query)
                st.rerun()
        else:
            start_time, resource_load_seconds, _timings, _corpus_n, _cv_sum, _cv_issues, _cv_err_msg = time.perf_counter(), 0.0, {}, 0, None, [], ""
            try:
                if _src_key == "local":
                    with st.spinner("Searching the paper library and preparing a cited answer…"):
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
                    with st.spinner(f"Searching {_src_short.lower()} and preparing a cited answer…"):
                        from src.llm_generator import generate_answer as _qa_generate_answer
                        from src.research_workflow import retrieve_selected_evidence
                        _rs = time.perf_counter(); pipeline = load_models(); resource_load_seconds = time.perf_counter() - _rs
                        _t0 = time.perf_counter(); evidence = _normalize_qa_evidence(retrieve_selected_evidence(query, _src_chunks, pipeline.embedding_model, pipeline.reranker, top_k=8)); _timings["retrieval_seconds"] = time.perf_counter() - _t0
                        if not evidence:
                            _ans_text = f"No matching passages were found in {_src_short} to answer this question reliably."; _ans_origin = f"Insufficient retrieved evidence in {_src_short}"
                        else:
                            _t1 = time.perf_counter(); _ans_text = _qa_generate_answer(query.strip(), evidence); _timings["answer_generation_seconds"] = time.perf_counter() - _t1
                            _ans_origin = f"📚 Cited passages from {_src_short} (shown directly below)" if str(_ans_text).startswith("Evidence fallback (Qwen") else f"📚 Cited answer from {_src_short} — check passages below"
            except Exception as error:
                with _chat_area:
                    st.error("Sorry, this question could not be answered from the papers. Please try again, or rephrase the question.")
                    st.caption(f"Technical detail: {error}")
            else:
                st.session_state["qa_chat_history"].append({"role": "user", "text": query.strip()})
                st.session_state["qa_scroll_to_latest"] = True
                st.session_state["qa_chat_history"].append({"role": "assistant", "mode": "research", "source_key": _src_key, "source_label": _src_short, "text": _ans_text, "origin": _ans_origin, "evidence": evidence, "cv_summary": _cv_sum, "cv_issues": _cv_issues, "cv_error": _cv_err_msg, "elapsed": time.perf_counter() - start_time, "resource_load": resource_load_seconds, "timings": _timings, "corpus_chunks": _corpus_n})
                st.session_state["qa_clear_input"] = True
                _qa_touch_active_chat(query)
                st.rerun()

    with _chat_area:
        _history = st.session_state.get("qa_chat_history", [])
        if not _history:
            _w_title = "✨ Ask anything" if _is_general else (f"💬 Chat with {_qa_html.escape(_src_short.lower())}" if _is_chatbot else f"📚 Ask {_qa_html.escape(_src_short.lower())} — with citations")
            _w_sub = "General questions, explanations, writing help — anything. To ask from papers instead, pick a paper mode above." if _is_general else ("Simple-language answers; the source passages stay tucked below each answer." if _is_chatbot else "Strict answers with citations — only what the papers actually say, nothing invented.")
            st.markdown(f'<div class="qa-welcome"><div class="qa-welcome-title">{_w_title}</div><div class="qa-welcome-sub">{_w_sub}</div></div>', unsafe_allow_html=True)
        else:
            for _msg in _history:
                if _msg["role"] == "user":
                    # Right-aligned question bubble (ChatGPT-style)
                    _q_html = _qa_html.escape(str(_msg["text"])).replace("\n", "<br>")
                    st.markdown(f'<div class="qa-user-row"><div class="qa-user-bubble">{_q_html}</div></div>', unsafe_allow_html=True)
                else:
                    _ev, _msg_mode = _msg.get("evidence") or [], _msg.get("mode", "research")
                    _msg_skey, _msg_slbl = _msg.get("source_key", "local"), _msg.get("source_label", "Local Corpus")
                    if _msg_mode == "research":
                        _badge, _badge_cls = f"📚 Cited · {_msg_slbl}", ""
                    elif _msg_skey == "none":
                        _badge, _badge_cls = "✨ General chat", " general"
                    else:
                        _badge, _badge_cls = f"💬 Chat with papers · {_msg_slbl}", " chat"
                    with st.container(border=True):
                        st.markdown(f'<span class="qa-mode-badge{_badge_cls}">{_qa_html.escape(_badge)}</span>', unsafe_allow_html=True)
                        st.markdown(str(_msg["text"]))
                        _meta = f'{_msg.get("elapsed", 0.0):.1f}s'
                        if _ev: _meta += f" · {len(_ev)} source passage(s)"
                        st.caption(_meta)
                        if _msg_mode == "research" and not _ev:
                            st.caption("⚠️ No matching passage was found in the papers, so no cited answer was invented.")
                        # ALL secondary detail lives in ONE collapsed bar:
                        # evidence, citation screening and timings are one
                        # click away, never stacked open in the history.
                        _detail_bits = []
                        if _ev: _detail_bits.append(f"{len(_ev)} source passage(s)")
                        if _msg.get("cv_summary"): _detail_bits.append("citation check")
                        _detail_bits.append("how this answer was made")
                        with st.expander("🔎 Details — " + " · ".join(_detail_bits), expanded=False):
                            if _msg.get("origin"):
                                st.caption(str(_msg["origin"]))
                            _cvs = _msg.get("cv_summary")
                            if _cvs:
                                st.markdown(f"**Citation & Metadata Screening ({_cvs['valid_citations']}/{_cvs['citations_checked']} valid)**")
                                c1, c2, c3, c4 = st.columns(4)
                                c1.metric("Citations Checked", _cvs["citations_checked"]); c2.metric("Valid Citations", _cvs["valid_citations"]); c3.metric("Flagged", _cvs["flagged_citations"]); c4.metric("Lexical Supported", f"{_cvs['lexical_supported_claims']}/{_cvs['total_claims']}")
                                for _iss in _msg.get("cv_issues") or []: st.warning(_iss)
                                st.caption("Automatic citation check only — please still verify important claims yourself.")
                            elif _msg.get("cv_error"):
                                st.caption("Automatic citation check was unavailable for this answer.")
                            elif _msg_mode == "research" and _msg_skey in ("selected", "uploaded") and _ev:
                                st.caption("Please verify claims against the source passages below.")
                            if _ev:
                                st.markdown("**📄 Evidence & citations**" if _msg_mode == "research" else "**📄 Sources used**")
                                for rank, item in enumerate(_ev, start=1):
                                    st.markdown(f"**Passage {rank} — Paper {item['paper_id']}, page {item['page']}**")
                                    st.caption(f"{item['title']} | {item['authors']} ({item['year']})" + (f" | DOI: {item['doi']}" if item.get("doi") else ""))
                                    if item.get("paper_url"): st.markdown(f"[Paper link]({item['paper_url']})")
                                    st.write(item["text"])
                                    if rank < len(_ev): st.divider()
                            timings = _msg.get("timings") or {}
                            _write_t = f"{timings['answer_generation_seconds']:.2f} sec" if "answer_generation_seconds" in timings else "skipped (no evidence)"
                            st.markdown("**⏱ How this answer was made**")
                            st.caption(
                                f"Loading {_msg.get('resource_load', 0.0):.2f} sec · "
                                f"Searching papers {timings.get('retrieval_seconds', 0):.2f} sec · "
                                f"Ranking passages {timings.get('reranking_seconds', 0):.2f} sec · "
                                f"Selecting evidence {timings.get('selection_and_cleaning_seconds', 0):.2f} sec · "
                                f"Writing answer {_write_t}"
                                + (f" · {_msg.get('corpus_chunks', 0)} passages searched" if _msg.get("corpus_chunks", 0) else "")
                            )
                            _flow = ("✨ General chat: your question → AI reply (no papers searched)." if _msg_skey == "none" else "💬 Chat: your question → matching paper passages → simple-language reply.") if _msg_mode == "chatbot" else "📚 Cited mode: your question → searched the papers → picked the best passages → wrote an answer with citations."
                            st.caption(_flow)
            st.markdown('<div id="qa-latest"></div>', unsafe_allow_html=True)
            if st.session_state.get("qa_scroll_to_latest"):
                st.session_state["qa_scroll_to_latest"] = False
                import streamlit.components.v1 as _qa_components
                _qa_components.html(
                    "<script>setTimeout(function(){var el=window.parent.document.getElementById('qa-latest');"
                    "if(el){el.scrollIntoView({behavior:'smooth',block:'end'});}},150);</script>",
                    height=0,
                )

with discovery_tab:
    # [5TAB_BANNER:discovery]
    _render_tab_banner("Search papers", "<strong>Search online papers</strong> and shortlist the best ones for deeper analysis.", tone="sky")
    st.subheader("🔎 Discover scholarly literature")
    topic = st.text_input(
        "Research topic",
        placeholder="e.g., evaluation of retrieval-augmented generation",
        key="discovery_topic",
    )
    st.button("↺ Start over", key="reset_discovery", on_click=_reset_discovery)
    result_limit = st.slider(
        "Maximum papers to show", min_value=1, max_value=30, value=20
    )
    if st.button("🔎 Search papers", key="search_openalex", type="primary", width="stretch"):
        if not topic.strip():
            st.warning("Please type a research topic first, then press Search.")
        else:
            try:
                from src.academic_search import search_across_sources

                with st.spinner("Searching online paper libraries…"):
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
        st.error("Paper search failed — please check your internet connection and try again. Asking from the built-in library (first tab) still works.")
        st.caption(f"Technical detail: {st.session_state['openalex_error']}")

    for source_error in st.session_state.get("discovery_source_errors", []):
        st.warning("One paper library did not respond, so these results may be incomplete.")

    _raw_disc = st.session_state.get("openalex_results", [])
    _filtered_disc = []
    if not _raw_disc and not st.session_state.get("openalex_error"):
        pass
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
                        "Priority": r['priority_tier'],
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
            st.info("No papers match the current filters — try unticking a filter above.")

    for number, paper in enumerate(_filtered_disc, start=1):
        _rec_meta = classify_record_type(paper)
        _clean_abs = clean_discovery_abstract(paper.get("abstract"))
        _pt = paper.get("priority_tier") or "Low"
        _ps = paper.get("priority_score") if paper.get("priority_score") is not None else 0
        with st.expander(f"{number}. [{_pt}] {paper['title']}", expanded=number == 1):
            st.caption(
                f"Priority: {_pt}  |  Type: {_rec_meta['label']}"
            )
            st.write(f"**Authors:** {paper.get('authors') or 'Not provided'}")
            st.write(f"**Year:** {paper.get('year') or 'Not provided'}")
            st.write(f"**DOI:** {paper.get('doi') or 'Not provided'}")
            if paper.get("url"):
                st.markdown(f"[Scholarly record]({paper['url']})")
            if _clean_abs:
                st.markdown("**Abstract (summary only, not full paper):**")
                st.write(_clean_abs)
            else:
                st.info("No abstract is available for this paper.")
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
    # Paper draft source priority: selected online papers (Multi-paper)
    # -> uploaded PDFs -> built-in demo library only as last fallback.
    def _draft_enrich(items, papers):
        by_id, by_title = {}, {}
        for _pp in papers or []:
            if not isinstance(_pp, dict):
                continue
            if _pp.get("paper_id"):
                by_id[str(_pp["paper_id"])] = _pp
            if _pp.get("title"):
                by_title[str(_pp["title"]).strip().lower()] = _pp
        out = []
        for _it in items or []:
            if not isinstance(_it, dict):
                continue
            item = dict(_it)
            text = str(item.get("text") or item.get("abstract") or item.get("clean_abstract") or "").strip()
            if not text:
                continue
            src = by_id.get(str(item.get("paper_id") or "")) or by_title.get(str(item.get("title") or "").strip().lower()) or {}
            for _k in ("title", "authors", "year", "doi", "paper_id"):
                if not item.get(_k) and src.get(_k):
                    item[_k] = src[_k]
            if not item.get("paper_url"):
                item["paper_url"] = item.get("url") or src.get("url") or src.get("paper_url") or ""
            item["text"] = text
            item.setdefault("title", "Untitled paper")
            item.setdefault("page", item.get("page_number", ""))
            out.append(item)
        return out

    def _draft_source():
        analysis = st.session_state.get("workbench_analysis") or {}
        if isinstance(analysis, dict) and (analysis.get("chunks") or analysis.get("evidence")):
            papers = analysis.get("papers") or []
            ev = _draft_enrich(analysis.get("evidence") or [], papers)
            # Use all chunks too so every selected paper appears in the draft,
            # not only the few passages retrieved for the multi-paper question.
            ev = ev + _draft_enrich(analysis.get("chunks") or [], papers)
            if ev:
                return ("selected", "📑 Your selected papers (from Multi-paper research)",
                        papers, ev, str(analysis.get("topic") or "").strip())
        # Selected in Scholarly discovery / Multi-paper but not analysed yet:
        # build evidence from the selected records themselves.
        records = st.session_state.get("workbench_results") or []
        labels = st.session_state.get("workbench_selected") or []
        if records and labels:
            chosen = [r for r in records if any(str(r.get("title") or "") and str(r.get("title")) in str(lbl) for lbl in labels)]
            ev = _draft_enrich(chosen, chosen)
            if ev:
                return ("selected", "📑 Your selected papers (from Scholarly discovery)",
                        chosen, ev, str(st.session_state.get("workbench_topic") or st.session_state.get("discovery_last_topic") or "").strip())
        uploaded = st.session_state.get("uploaded_analysis") or {}
        if isinstance(uploaded, dict) and uploaded.get("chunks"):
            papers = uploaded.get("papers") or []
            ev = _draft_enrich(uploaded.get("chunks") or [], papers)
            if ev:
                return ("uploaded", "📄 Your uploaded PDFs", papers, ev, "")
        return ("builtin", f"📚 Built-in demo library ({paper_count} papers)", [], [], "")

    _draft_src_key, _draft_src_label, _draft_src_papers, _draft_src_evidence, _draft_src_topic = _draft_source()
    _render_tab_banner(_draft_src_label, "<strong>Build your complete paper draft</strong> — gaps, literature table, problem statement, methodology and conclusion, from your own selected papers.", tone="teal")
    st.subheader("🧩 Paper draft & gaps")
    if _draft_src_key == "selected":
        st.success(f"✅ Draft will be built from your **{len(_draft_src_papers)} selected paper(s)**" + (f" on **{_draft_src_topic}**" if _draft_src_topic else "") + " — the same papers from Multi-paper research.")
    elif _draft_src_key == "uploaded":
        st.success(f"✅ Draft will be built from your **{len(_draft_src_papers)} uploaded PDF(s)**.")
    else:
        st.info("No selected papers yet — draft will use the built-in demo library. For your own topic, first pick papers in 🔎 Scholarly discovery → 📑 Multi-paper research, or upload PDFs in tab 1, then come here.")
    if _draft_src_papers:
        with st.expander(f"Papers used for this draft ({len(_draft_src_papers)})", expanded=False):
            for _pp in _draft_src_papers:
                _t = str((_pp or {}).get("title") or "Untitled paper").strip()
                _y = str((_pp or {}).get("year") or "").strip()
                st.markdown(f"- {_t}" + (f" ({_y})" if _y and _y.lower() not in ("nan", "none") else ""))
    if _draft_src_topic and not str(st.session_state.get("draft_topic") or "").strip():
        st.session_state["draft_topic"] = _draft_src_topic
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
    st.button("↺ Start over", key="reset_gap_outline", on_click=_reset_gap_outline)
    if st.button("🧩 Build my full paper draft", key="retrieve_draft_evidence", type="primary", width="stretch"):
        if not draft_topic.strip():
            st.warning("Please type your research topic first.")
        else:
            from src.paper_drafter import deduplicate_evidence
            errors = []
            if _draft_src_evidence:
                with st.spinner(f"Building your paper draft from {_draft_src_label}…"):
                    collected = list(_draft_src_evidence)
                st.session_state["draft_source_label"] = _draft_src_label
            else:
                questions = [line.strip() for line in draft_questions.splitlines() if line.strip()]
                collected = []
                with st.spinner("Reading the paper library and collecting cited passages…"):
                    try:
                        pipeline = load_models()
                    except Exception:
                        errors.append("The paper library could not be loaded. Please restart the app and try again.")
                    else:
                        for question in questions:
                            try:
                                result = pipeline.answer_question(f"{question} Research topic: {draft_topic.strip()}.")
                            except Exception as error:
                                errors.append(f"{question}: {error}")
                            else:
                                collected.extend(result["evidence"])
                st.session_state["draft_source_label"] = _draft_src_label
            st.session_state["draft_evidence"] = deduplicate_evidence(collected)
            st.session_state["draft_retrieval_errors"] = errors

    if "draft_evidence" not in st.session_state:
        pass
    for error in st.session_state.get("draft_retrieval_errors", []):
        st.error(f"Something went wrong while collecting passages: {error}")

    draft_evidence = st.session_state.get("draft_evidence", [])
    if draft_evidence:
        st.success(
            f"Draft built from {st.session_state.get('draft_source_label', _draft_src_label)} — "
            f"{len(draft_evidence)} cited passages from "
            f"{len({item.get('title') for item in draft_evidence})} papers."
        )
        selected_indices = st.multiselect(
            "Passages to include in the paper (untick any you don't want)",
            options=list(range(len(draft_evidence))),
            default=list(range(len(draft_evidence))),
            format_func=lambda index: (
                f"{draft_evidence[index].get('title', 'Untitled paper')} | "
                f"Page {draft_evidence[index].get('page', 'Unknown')}"
            ),
        )
        from src.paper_drafter import build_paper_draft

        draft = build_paper_draft(
            draft_topic,
            [draft_evidence[index] for index in selected_indices],
        )
        _selected_evidence = [draft_evidence[index] for index in selected_indices]
        paper_markdown = _build_full_paper_markdown(draft_topic, draft, _selected_evidence)
        st.success("✅ Your complete paper draft is ready — abstract, literature table, gaps, problem statement, methodology, conclusion and references. Download it as PDF below.")
        st.caption("AI-drafted from your selected papers. Please review, edit and verify claims/references before submission.")
        st.markdown(paper_markdown)
        safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in (draft_topic or draft["title"])).strip("_") or "research_paper"
        _dl1, _dl2 = st.columns(2)
        _pdf_bytes = _markdown_to_pdf_bytes(paper_markdown, draft_topic)
        if _pdf_bytes:
            _dl1.download_button(label="📄 Download Full Paper (PDF)", data=_pdf_bytes, file_name=f"{safe_name}_paper.pdf", mime="application/pdf", width="stretch", key="download_full_paper_pdf")
        else:
            _dl1.info("PDF export needs PyMuPDF (already in requirements.txt). Markdown download is available.")
        _dl2.download_button(label="📝 Download Full Paper (Markdown)", data=paper_markdown, file_name=f"{safe_name}_paper.md", mime="text/markdown", width="stretch", key="download_full_paper_md")
    elif "draft_evidence" in st.session_state:
        st.info(
            "No matching passages were found for this topic, so no paper draft "
            "was created. Select papers in Scholarly discovery / Multi-paper research first, or try a broader topic."
        )


with workbench_tab:
    # [5TAB_BANNER:workbench]
    _render_tab_banner("Selected online papers", "<strong>Compare selected papers</strong> — table + gaps + answer only. The paper draft is built in the last tab. <strong>Next: 🧩 Paper draft &amp; gaps tab.</strong>", tone="amber")
    st.subheader("📑 Multi-paper research")
    research_topic = st.text_input(
        "Research topic",
        placeholder="e.g., retrieval-augmented generation evaluation",
        key="workbench_topic",
    )
    st.button("↺ Start over", key="reset_workbench", on_click=_reset_workbench)
    search_limit = st.slider(
        "Maximum papers to show",
        min_value=2,
        max_value=30,
        value=20,
        key="workbench_limit",
    )
    if st.button("🔎 Search papers", key="workbench_search", type="primary", width="stretch"):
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

                with st.spinner("Searching online paper libraries…"):
                    records, source_errors = search_across_sources(
                        research_topic, max_results=search_limit
                    )
                st.session_state["workbench_results"] = sort_papers_by_priority(records)
                st.session_state["workbench_search_errors"] = source_errors
            except Exception as error:
                st.session_state["workbench_search_errors"] = [str(error)]
                st.session_state["workbench_results"] = []

    for error in st.session_state.get("workbench_search_errors", []):
        st.warning("One paper library did not respond, so results may be incomplete. You can still continue.")

    records = st.session_state.get("workbench_results", [])
    if not records and "workbench_analysis" not in st.session_state:
        pass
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
                f"{_r['index']}. [{_r['priority_tier']}] "
                f"{_r['title']} | {_r['source']} | {_r['year']} | {_r['doi'] or 'DOI unavailable'}"
            )
            labels[_lbl] = _paper
            if _r["abstract_status"] == "Indexed":
                _abs_labels.append(_lbl)

        with st.expander("Papers found (best matches first)", expanded=True):
            st.dataframe(
                [
                    {
                        "#": r["index"],
                        "Priority": r['priority_tier'],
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
            "Tick the papers to analyze (up to 30)",
            options=list(labels),
            key="workbench_selected",
        )
        if len(selected_labels) > 30:
            st.warning("Select at most 30 papers per analysis run.")
            selected_labels = selected_labels[:30]

        analysis_mode = st.radio(
            "How deeply should I read the papers?",
            options=[
                "⚡ Fast — use abstracts only (recommended, a few seconds)",
                "🔍 Deep — download full PDFs (slower, more detail)",
            ],
            index=0,
            key="workbench_mode",
        )
        analysis_question = st.text_input(
            "Your research question (answers will cite these papers)",
            value=f"What do these papers report about {research_topic.strip() or st.session_state.get('discovery_last_topic') or 'these selected papers'}?",
            key="workbench_question",
        )
        if st.button("📑 Analyze selected papers", key="workbench_analyze", type="primary", width="stretch"):
            _eff_topic = (
                research_topic.strip()
                or str(st.session_state.get("discovery_last_topic") or "").strip()
                or "selected literature"
            )
            if not selected_labels:
                st.warning("Please tick at least one paper above, then press Analyze.")
            else:
                from src.academic_search import extract_fast_abstract_analysis

                selected_papers = [labels[label] for label in selected_labels]
                st.session_state.pop("workbench_analysis", None)
                st.session_state.pop("workbench_availability", None)
                st.session_state.pop("workbench_claim_result", None)
                st.session_state.pop("workbench_citations", None)
                st.session_state.pop("workbench_crossref_checks", None)

                if analysis_mode.startswith("⚡"):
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
                            st.write("Step 3/3: Assembling comparison table and research gaps...")
                            draft = {}  # paper draft only in last tab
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
                                "None of the selected papers has an abstract available. "
                                "Pick papers marked Abstract = Indexed, or switch to the Deep option above."
                            )
                        else:
                            st.error("Analysis could not be completed. Please try again with fewer papers.")
                            st.caption(f"Technical detail: {error}")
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
                            st.write(f"Step 2/4: Read {len(corpus['chunks'])} passages. Loading the local AI models (first time may take ~1 minute)…")
                            pipeline = load_models()
                            st.write("Step 3/4: Retrieving top evidence passages per paper...")
                            evidence = []
                            for _pi, paper in enumerate(corpus["papers"], start=1):
                                paper_chunks = [
                                    item for item in corpus["chunks"]
                                    if item["paper_id"] == paper_id_for_record(paper)
                                ]
                                st.write(f"  - Retrieving paper {_pi}/{len(corpus['papers'])}: {str(paper.get('title') or 'Untitled')[:70]}")
                                evidence.extend(
                                    retrieve_selected_evidence(
                                        analysis_question,
                                        paper_chunks,
                                        pipeline.embedding_model,
                                        pipeline.reranker,
                                        top_k=3,
                                    )
                                )
                            st.write("Step 4/4: Generating cited answer, comparison table and gaps...")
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
                            draft = {}  # paper draft only in last tab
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
                            st.error("Analysis could not be completed. Please try again, or use the Fast option above.")
                            st.caption(f"Technical detail: {error}")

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
        _mode_label = "Fast abstract analysis" if _fast_data else "Deep full-text analysis"
        _prepared_count = len(analysis["papers"]) - unavailable_count

        st.markdown(
            f'<div class="lit-hero-bar">'
            f'<div class="lit-title">{_html.escape(_mode_label)} &mdash; {_html.escape(str(analysis.get("topic") or "Selected Papers"))}</div>'
            f'<div class="lit-sub">Everything is on one page: first the Table, then Gaps (in points), then the Answer. For the paper draft, go to the last tab.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.success(
            f"Prepared {_prepared_count} of {len(analysis['papers'])} selected records "
            f"into {len(analysis['chunks'])} cited passages."
        )
        _sc1, _sc2, _sc3, _sc4 = st.columns(4)
        _sc1.metric("Selected Papers", len(analysis["papers"]))
        _sc2.metric("Full-Text PDFs", full_text_count)
        _sc3.metric("Papers Read", abstract_count)
        _sc4.metric("Unavailable", unavailable_count)

        if analysis["errors"] or unavailable_count:
            with st.expander(f"Retrieval notes & skipped records ({len(analysis['errors'])})", expanded=False):
                for error in analysis["errors"]:
                    st.warning(error)
                if unavailable_count or (not _fast_data and abstract_count):
                    st.caption("Tip: If a publisher blocked automated PDF download (e.g., IEEE/ACM/SSRN), download the PDF manually and add it in the 📄 Upload PDFs tab (first tab).")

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
                _st_flag = "Selected paper"
                _prob = str(_r.get("Problem") or "").strip()
                _theme = _r["title"] if (not _prob or _prob.lower().startswith("not ")) else f"{_r['title']}\n\nFocus: {_prob}"
                _lit_rows.append({
                    "Authors": _fmt_authors(_r.get("authors"), _r.get("year")),
                    "Theme": _theme,
                    "Method": _join_unique_passages([[_r.get("Methodology")], [_r.get("Datasets")]], "Not stated in abstract"),
                    "Core Contribution": _join_unique_passages([[_r.get("Objectives")]], "Not stated in abstract"),
                    "Key Finding": _join_unique_passages([[_r.get("Metrics / Findings")]], "Not stated in abstract"),
                    "Limitation": _join_unique_passages([[_r.get("Limitations / Gaps")]], "Not stated in abstract"),
                    "Source": _st_flag, "_context": str(_r.get("clean_abstract") or _r.get("abstract") or ""),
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
                    _src_lbl = "Selected paper"
                else:
                    _src_lbl = "Selected paper"
                _lit_rows.append({
                    "Authors": _fmt_authors(_p.get("authors"), _p.get("year")),
                    "Theme": _row.get("title") or _p.get("title") or "Untitled",
                    "Method": _join_unique_passages([_row.get("Methodology"), _row.get("Models"), _row.get("Datasets")], "Not stated in extracted text"),
                    "Core Contribution": _join_unique_passages([_row.get("Objectives")], "Not stated in extracted text"),
                    "Key Finding": _join_unique_passages([_row.get("Findings"), _row.get("Evaluation metrics")], "Not stated in extracted text"),
                    "Limitation": _join_unique_passages([_row.get("Limitations")], "Not stated in extracted text"),
                    "Source": _src_lbl, "_context": " ".join(str(_x.get("quote") or "") for _f in fields_ctx for _x in _row.get(_f, [])) if False else " ".join(str(_x.get("quote") or "") for _f in ("Objectives","Methodology","Models","Datasets","Findings","Evaluation metrics","Limitations") for _x in _row.get(_f, [])),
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
                _st_flag = "Selected paper"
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
                    "Source": _st_flag, "_context": str(_r.get("clean_abstract") or _r.get("abstract") or ""),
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
                    "Source": _lr["Source"], "_context": " ".join([_m_txt, _o_txt, _f_txt, _l_txt]),
                })

        _fill_literature_rows(_lit_rows); _fill_literature_rows(_lit_sum_rows)
        _lit_sum_df = pd.DataFrame(_lit_sum_rows)
        _lit_sum_csv = _lit_sum_df.to_csv(index=False).encode("utf-8-sig")
        _lit_df = pd.DataFrame(_lit_rows)
        _lit_csv = _lit_df.to_csv(index=False).encode("utf-8-sig")
        draft = analysis["draft"]

        if True:  # 1) Table + Gaps (single scrolling result, no sub-tabs)
            st.subheader("📊 Comparison table")
            _lit_view = st.radio(
                "Table view",
                ["Compact Summary (Black Book / Paper)", "Verbatim Quotes (Evidence Audit)"],
                horizontal=True,
                key="lit_table_view",
                label_visibility="collapsed",
            )
            st.caption(
                "Formatted deterministically from extracted content ("
                + "selected papers"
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
            st.caption("The table CSV and the PDF with the table are in Downloads below.")
            st.divider()
            st.subheader("🧩 Research gaps & future directions")
            _rendered_any_gap = False
            _seen_gap_quotes = set()
            if _fast_data and _fast_data.get("synthesized_gaps"):
                st.markdown("**Recurring & Benchmarking Gaps Across Selected Papers**")
                for _gi, _g in enumerate(_fast_data["synthesized_gaps"], 1):
                    _rendered_any_gap = True
                    _seen_gap_quotes.add(_re_wb.sub(r"\s+", " ", str(_g.get("evidence") or "")).strip().lower())
                    st.markdown(
                        f"{_gi}. **{_g['theme']}** ({_g['kind']} — {_g['count']}/{_g['total']} papers)\n"
                        f"   - {_g['evidence']}\n"
                        f"   - Sources: {_g['citations']}"
                    )
            elif analysis["gaps"].get("inferred_opportunities"):
                st.markdown("**Recurring Research Challenges (Inferred)**")
                for _gi, _opp in enumerate(analysis["gaps"]["inferred_opportunities"], 1):
                    _rendered_any_gap = True
                    st.markdown(
                        f"{_gi}. **{_opp['theme']}**\n"
                        f"   - {_opp['label']}\n"
                        f"   - Source: {_opp['citation']}"
                    )

            _exp_gaps = [
                _eg for _eg in analysis["gaps"].get("explicit_gaps", [])
                if _re_wb.sub(r"\s+", " ", str(_eg.get("quote") or "")).strip().lower() not in _seen_gap_quotes
            ]
            if _exp_gaps:
                st.markdown("**Explicit Gap Statements in Retrieved Text**")
                for _gi, _eg in enumerate(_exp_gaps, 1):
                    _rendered_any_gap = True
                    st.markdown(
                        f"{_gi}. \u201c{_eg['quote']}\u201d\n"
                        f"   - Source: {_eg['citation']}"
                    )

            _fut_dirs = analysis["gaps"].get("future_directions", [])
            if _fut_dirs:
                st.markdown("**Author-Stated Future Directions**")
                for _gi, _fd in enumerate(_fut_dirs, 1):
                    _rendered_any_gap = True
                    st.markdown(
                        f"{_gi}. \u201c{_fd['quote']}\u201d\n"
                        f"   - Source: {_fd['citation']}"
                    )

            if not _rendered_any_gap:
                st.info("No explicit research-gap statement or multi-paper recurring theme was identified in the extracted text.")

        st.divider()
        if True:  # 2) Answer
            st.subheader("💬 Answer from these papers (with citations)")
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
                        st.caption("Automatic citation check only — please still verify important claims yourself.")
                except Exception as cv_err:
                    st.caption(f"Citation screening unavailable: {cv_err}")

            st.subheader("📄 Source passages used")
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
                            f"DOI: {item.get('doi') or 'not available'}"
                        )
            else:
                st.warning("No matching passage was found in the selected papers for this question.")


        st.divider()
        if True:  # 3) Paper details (kept, user wants this)
            st.subheader("📑 Paper details")
            st.caption("Click any paper to see its title, authors, year, abstract, source and the exact sentences behind the table.")
            # Complete per-paper info (full abstract, all links); only
            # genuinely missing fields show "Not available".
            try:
                from src.academic_search import build_discovery_rows as _bdr
                _disc_rows = _bdr(analysis["papers"])
            except Exception:
                _disc_rows = []
            _disc_by_title = {str(_d.get("title") or "").strip().lower(): _d for _d in _disc_rows}
            def _full(v):
                _t = str(v or "").strip()
                return _t if _t.lower() not in ("", "nan", "none", "not provided", "not available") else "Not available"
            def _link(label, url):
                _u = str(url or "").strip()
                if _u and not _u.startswith("http"):
                    _u = f"https://doi.org/{_u}" if label == "DOI" else _u
                st.markdown(f"**{label}:** [{_u}]({_u})" if _u.startswith("http") else f"**{label}:** Not available")
            for _pi, _row in enumerate(analysis["comparison"], 1):
                _pp = _paper_by_id.get(str(_row.get("paper_id") or ""), {})
                if not _pp and _pi - 1 < len(analysis["papers"]):
                    _pp = analysis["papers"][_pi - 1]
                _d = _disc_by_title.get(str(_row["title"]).strip().lower(), {})
                if not _d and _pi - 1 < len(_disc_rows):
                    _d = _disc_rows[_pi - 1]
                _authors_full = _pp.get("authors")
                if isinstance(_authors_full, (list, tuple)):
                    _authors_full = ", ".join(str(_a).strip() for _a in _authors_full if str(_a or "").strip())
                with st.expander(f"{_pi}. {_row['title']}", expanded=False):
                    st.markdown(f"**Title:** {_full(_pp.get('title') or _row['title'])}")
                    st.markdown(f"**Authors (all):** {_full(_authors_full or _d.get('authors'))}")
                    st.markdown(f"**Year:** {_full(_pp.get('year') or _d.get('year'))}")
                    st.markdown(f"**Journal:** {_full(_pp.get('journal') or _d.get('journal') or _pp.get('source') or _d.get('source'))}")
                    st.markdown(f"**Type:** {_full(_d.get('record_type') or _row.get('content_type'))}  |  **Priority:** {_full(_d.get('priority_tier'))}")
                    _link("DOI", _pp.get("doi") or _d.get("doi"))
                    _link("Paper URL", _pp.get("url") or _pp.get("paper_url") or _d.get("url"))
                    _link("PDF URL", _pp.get("pdf_url") or _d.get("pdf_url"))
                    _abs = str(_pp.get("abstract") or _pp.get("clean_abstract") or _d.get("clean_abstract") or "").strip()
                    st.markdown("**Abstract (full):**")
                    st.write(_abs if _abs else "Not available")
                    st.caption(f"Paper ID: {_row['paper_id']}  |  Content: {_row['content_type']}")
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
                    "cited_paper_ids": [(passage.get("evidence") or {}).get("paper_id") or row.get("paper_id")],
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
                "Papers in table", len(_lit_sum_rows)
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

        st.divider()
        st.subheader("⬇️ Downloads")
        st.caption("There are only 2 downloads here: the table CSV, and the PDF with table + gaps + answer. The complete paper draft is in the 🧩 Paper draft & gaps tab.")
        from src.pdf_reports import literature_table_pdf
        _gap_pts = []
        if _fast_data and _fast_data.get("synthesized_gaps"):
            _gap_pts = [f"{_g['theme']}: {_g['evidence']}" for _g in _fast_data["synthesized_gaps"]]
        elif analysis["gaps"].get("inferred_opportunities"):
            _gap_pts = [f"{_o['theme']}: {_o['label']}" for _o in analysis["gaps"]["inferred_opportunities"]]
        _gap_pts += [str(_eg.get("quote") or "") for _eg in analysis["gaps"].get("explicit_gaps", [])]
        _dc1, _dc2 = st.columns(2)
        _dc1.download_button(
            "📊 Download Table (CSV)",
            data=_lit_sum_csv,
            file_name=f"literature_table_{_wb_slug}.csv",
            mime="text/csv", width="stretch", key="download_table_csv_main",
        )
        _dc2.download_button(
            "📄 Download Report with Table (PDF)",
            data=literature_table_pdf(analysis["topic"], _lit_sum_rows, _gap_pts, analysis.get("answer", "")),
            file_name=f"multi_paper_report_{_wb_slug}.pdf",
            mime="application/pdf", width="stretch", key="download_report_table_pdf",
        )
        st.success("✅ Analysis complete! Now go to the **🧩 Paper draft & gaps** tab — the complete paper draft (PDF) will be built there from these same papers.")



with upload_tab:
    # Step 1 of the journey: upload + manage files only. Questions are
    # asked in the Research Q&A tab (no duplicate Q&A here).
    _render_tab_banner("Your PDFs (this session only)", "<strong>Upload your own PDFs</strong> here, then ask questions in the Research Q&A tab.", tone="violet")
    st.subheader("📄 Upload your PDFs")
    upload_generation = st.session_state.setdefault("upload_generation", 0)
    uploader_key = "research_pdf_uploads" if upload_generation == 0 else f"research_pdf_uploads_{upload_generation}"
    uploads = st.file_uploader(
        "Choose one or more PDF documents", type=["pdf"], accept_multiple_files=True,
        key=uploader_key,
    )
    roles = {}
    if uploads:
        from src.uploaded_documents import ROLES, infer_role

        st.markdown("**What is each file?** (research paper, template, guideline…)")
        for number, uploaded in enumerate(uploads, start=1):
            upload_key = f"{number}:{uploaded.name}"
            roles[upload_key] = st.selectbox(
                f"{number}. {uploaded.name}", options=ROLES, index=ROLES.index(infer_role(uploaded.name)),
                key=f"upload_role_{number}" if upload_generation == 0 else f"upload_role_{upload_generation}_{number}",
            )
        st.button("Clear Uploads", key="clear_upload_selection", on_click=_clear_upload_selection)
    if st.button("📄 Prepare my PDFs", type="primary", key="prepare_uploaded_pdfs", width="stretch"):
        if not uploads:
            st.warning("Please upload at least one PDF first.")
        else:
            st.session_state.pop("uploaded_analysis", None)
            st.session_state.pop("uploaded_processing_report", None)
            try:
                from src.uploaded_documents import process_uploaded_pdfs

                with st.spinner("Reading your PDFs…"):
                    processed = process_uploaded_pdfs(uploads, roles)
                    st.session_state["uploaded_processing_report"] = processed
                    research_docs = [doc for doc in processed["documents"] if doc["role"] == "Research paper" and doc["content_status"] == "text extracted"]
                    evidence_chunks = [item for item in processed["chunks"] if item.get("role") == "Research paper"]
                    if not evidence_chunks:
                        raise ValueError("No readable research-paper text was found. Mark your papers as 'Research paper' above; template/reference documents are not used for answers.")
                st.session_state["uploaded_analysis"] = {
                    "processed": processed, "papers": research_docs, "chunks": evidence_chunks,
                }
                st.session_state["qa_uploaded_ready_seen"] = False
                st.rerun()
            except Exception as error:
                st.error("Your PDFs could not be prepared. Check that each research paper is marked as 'Research paper' above, then try again.")
                st.caption(f"Technical detail: {error}")
    st.button("↺ Start over", key="reset_upload_form", on_click=_reset_upload_form)

    uploaded_analysis = st.session_state.get("uploaded_analysis")
    processing_report = st.session_state.get("uploaded_processing_report")
    if uploaded_analysis and uploaded_analysis.get("chunks"):
        _n_papers = len(uploaded_analysis.get("papers") or [])
        st.success(f"✅ PDFs ready — {_n_papers} paper(s) prepared. Now go to the **💬 Research Q&A** tab (next tab) and ask your question.")
    elif not uploads and not processing_report:
        pass
    if processing_report:
        for error in processing_report["errors"]:
            st.warning(error)
        st.subheader("📄 Your files")
        st.dataframe(pd.DataFrame(processing_report["documents"]), width="stretch")
