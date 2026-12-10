"""
ClauseIQ — Obsidian & Teal Design System (v2: High-Readability Desktop Scale)
Generous typography (15–16px body), zero header clipping, full-viewport pane
structure, and rich visual artefacts (KPI strip, corpus breakdown bar,
scenario cards, framed PDF bezel). 100% local CSS/SVG.
"""

from __future__ import annotations

import html

DOC_TYPE_BADGES = {
    "policy": ("rgba(99, 102, 241, 0.18)", "#A5B4FC", "#6366F1", "POLICY"),
    "endorsement": ("rgba(245, 158, 11, 0.18)", "#FBBF24", "#F59E0B", "ENDORSEMENT"),
    "exclusion": ("rgba(244, 63, 94, 0.18)", "#FB7185", "#F43F5E", "EXCLUSION"),
    "claim": ("rgba(20, 184, 166, 0.18)", "#2DD4BF", "#14B8A6", "CLAIM"),
    "unknown": ("rgba(161, 161, 170, 0.18)", "#D4D4D8", "#71717A", "DOCUMENT"),
}


CUSTOM_CSS = """
<style>
    /* ─── Global Obsidian Canvas + Subtle Teal Ambient Glow ─── */
    html, body, [class*="css"] {
        font-size: 16px !important;
    }
    .stApp {
        background:
            radial-gradient(ellipse 70% 32% at 55% 0%, rgba(20, 184, 166, 0.09), transparent 70%),
            #09090B !important;
        color: #FAFAFA;
    }
    /* Generous top padding so Streamlit's fixed top bar NEVER clips content */
    .block-container {
        padding-top: 3.6rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(9, 9, 11, 0.85) !important;
        backdrop-filter: blur(10px);
        border-bottom: 1px solid #1E1E24;
    }

    /* ─── Wider, Readable Sidebar Rail (collapses cleanly to 0px) ─── */
    section[data-testid="stSidebar"] {
        background-color: #101014 !important;
        border-right: 1px solid #27272A;
        transition: width 0.2s ease, min-width 0.2s ease;
    }
    section[data-testid="stSidebar"][aria-expanded="true"] {
        min-width: 280px !important;
        max-width: 310px !important;
    }
    section[data-testid="stSidebar"][aria-expanded="false"] {
        min-width: 0px !important;
        width: 0px !important;
        border-right: none !important;
    }
    section[data-testid="stMain"],
    [data-testid="stAppViewContainer"] > .main {
        flex: 1 1 auto !important;
        width: 100% !important;
        min-width: 0 !important;
        transition: margin 0.2s ease, padding 0.2s ease;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.2rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .rail-section {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #71717A;
        margin: 1.35rem 0 0.55rem 0;
    }

    /* Brand Header */
    .brand-row {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid #27272A;
        margin-bottom: 0.85rem;
    }
    .brand-badge {
        width: 42px;
        height: 42px;
        border-radius: 11px;
        background: linear-gradient(135deg, #2DD4BF 0%, #0D9488 100%);
        color: #042F2E;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.3rem;
        box-shadow: 0 0 22px rgba(20, 184, 166, 0.32);
        flex-shrink: 0;
    }
    .brand-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #FAFAFA;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .brand-sub {
        font-size: 0.86rem;
        color: #A1A1AA;
        margin-top: 2px;
    }

    /* Live Status Pill */
    .status-pill {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.88rem;
        font-weight: 600;
        padding: 0.45rem 0.75rem;
        border-radius: 10px;
        border: 1px solid rgba(20, 184, 166, 0.35);
        background: rgba(20, 184, 166, 0.12);
        color: #2DD4BF;
    }
    .status-pill.offline {
        border-color: rgba(244, 63, 94, 0.40);
        background: rgba(244, 63, 94, 0.12);
        color: #FB7185;
    }
    .status-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #2DD4BF;
        box-shadow: 0 0 10px #14B8A6;
        flex-shrink: 0;
    }
    .status-pill.offline .status-dot {
        background: #FB7185;
        box-shadow: 0 0 10px #F43F5E;
    }

    /* ─── Top Hero & KPI Artefact Strip ─── */
    .hero-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 1.1rem 1.35rem;
        background: linear-gradient(135deg, #13131A 0%, #101518 100%);
        border: 1px solid #27272A;
        border-radius: 14px;
        margin-bottom: 1.15rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #FAFAFA;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #A1A1AA;
        margin-top: 0.25rem;
    }
    .pipeline-flow {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.82rem;
    }
    .flow-node {
        background: #18181F;
        border: 1px solid #2E2E36;
        color: #E4E4E7;
        padding: 0.3rem 0.65rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .flow-node.teal {
        border-color: rgba(20, 184, 166, 0.45);
        background: rgba(20, 184, 166, 0.12);
        color: #2DD4BF;
    }
    .flow-arrow { color: #52525B; font-weight: 700; }

    /* KPI / Metric Artefact Cards */
    .kpi-card {
        background: #131318;
        border: 1px solid #27272A;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        transition: border-color 0.15s ease;
    }
    .kpi-card:hover { border-color: #3F3F46; }
    .kpi-label {
        font-size: 0.80rem;
        font-weight: 600;
        color: #A1A1AA;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #FAFAFA;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        margin-top: 0.25rem;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #71717A;
        margin-top: 0.25rem;
    }
    .kpi-value.teal { color: #2DD4BF; }
    .kpi-value.amber { color: #FBBF24; }
    .kpi-value.indigo { color: #A5B4FC; }

    /* ─── Buttons & Form Controls (Larger, Crisp) ─── */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        min-height: 44px !important;
        font-size: 0.95rem !important;
        border-radius: 10px !important;
        padding: 0.45rem 1rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background: linear-gradient(180deg, #14B8A6 0%, #0D9488 100%) !important;
        color: #042F2E !important;
        font-weight: 700 !important;
        border: 1px solid #2DD4BF !important;
    }
    .stButton > button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        filter: brightness(1.08);
        box-shadow: 0 0 18px rgba(20, 184, 166, 0.35);
    }
    .stButton > button[kind="secondary"] {
        background-color: #14141A !important;
        color: #F4F4F5 !important;
        border: 1px solid #2E2E36 !important;
        font-weight: 500 !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #1C1C24 !important;
        border-color: #14B8A6 !important;
        color: #2DD4BF !important;
    }

    /* Dashed Upload Dropzone */
    [data-testid="stFileUploader"] section {
        background-color: #121217 !important;
        border: 2px dashed #3F3F46 !important;
        border-radius: 14px !important;
        padding: 1.4rem 1.2rem !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #14B8A6 !important;
    }

    /* ─── Pane Headers & Corpus Breakdown Bar ─── */
    .pane-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.9rem 1.15rem;
        background: #13131A;
        border: 1px solid #27272A;
        border-radius: 12px;
        margin-bottom: 0.9rem;
    }
    .pane-header-left {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .ai-avatar {
        width: 38px;
        height: 38px;
        border-radius: 50%;
        background: linear-gradient(135deg, #2DD4BF 0%, #0F766E 100%);
        color: #042F2E;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.95rem;
        flex-shrink: 0;
    }
    .pane-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #FAFAFA;
        line-height: 1.2;
    }
    .pane-sub {
        font-size: 0.86rem;
        color: #2DD4BF;
        margin-top: 2px;
    }

    /* Corpus proportion bar artefact */
    .corpus-bar-wrap {
        background: #131318;
        border: 1px solid #27272A;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin: 0.75rem 0 0.9rem 0;
    }
    .corpus-bar-track {
        display: flex;
        height: 10px;
        border-radius: 999px;
        overflow: hidden;
        background: #27272A;
        margin: 0.5rem 0 0.6rem 0;
    }
    .corpus-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem 1rem;
        font-size: 0.84rem;
        color: #D4D4D8;
    }

    /* Knowledge Base Rows */
    .kb-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        background: #14141A;
        border: 1px solid #27272A;
        border-radius: 11px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.45rem;
    }
    .kb-name {
        font-size: 0.98rem;
        font-weight: 600;
        color: #FAFAFA;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kb-meta {
        font-size: 0.84rem;
        color: #A1A1AA;
        margin-top: 4px;
    }
    .indexed-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(20, 184, 166, 0.15);
        color: #2DD4BF;
        border: 1px solid rgba(20, 184, 166, 0.35);
        flex-shrink: 0;
    }
    .type-pill {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    /* ─── Chat Bubbles & Grounded Answer Cards ─── */
    .chat-user-wrap {
        display: flex;
        justify-content: flex-end;
        margin: 0.85rem 0 0.65rem 0;
    }
    .chat-user-bubble {
        max-width: 84%;
        background: linear-gradient(135deg, #14B8A6 0%, #0D9488 100%);
        color: #042F2E;
        font-weight: 600;
        font-size: 1.02rem;
        line-height: 1.5;
        padding: 0.8rem 1.15rem;
        border-radius: 16px 16px 4px 16px;
        box-shadow: 0 4px 18px rgba(20, 184, 166, 0.22);
    }
    .chat-welcome-card {
        background: linear-gradient(180deg, #15151C 0%, #111116 100%);
        border: 1px solid #27272A;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        font-size: 1.02rem;
        line-height: 1.6;
        color: #F4F4F5;
    }
    .scenario-tag {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #2DD4BF;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }

    /* Compact Telemetry Strip */
    .telemetry-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.5rem 0.9rem;
        padding: 0.55rem 0.85rem;
        margin: 0.35rem 0 0.75rem 0;
        background: #111116;
        border: 1px solid #27272A;
        border-radius: 9px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.84rem;
        color: #A1A1AA;
    }
    .telemetry-strip .t-model {
        color: #FAFAFA;
        background: #27272A;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        font-weight: 600;
    }
    .telemetry-strip .t-score { color: #2DD4BF; font-weight: 700; }
    .telemetry-strip .t-score.low { color: #FB7185; }

    /* Source Citation Cards */
    .source-card {
        background: #121217;
        border: 1px solid #27272A;
        border-left: 4px solid #14B8A6;
        padding: 0.75rem 1rem;
        margin-bottom: 0.4rem;
        border-radius: 10px;
        font-size: 0.92rem;
        color: #F4F4F5;
    }
    .source-card.active {
        background: rgba(20, 184, 166, 0.11);
        border-color: #14B8A6;
        border-left: 4px solid #F59E0B;
        box-shadow: 0 0 0 1px rgba(20, 184, 166, 0.30);
    }
    .source-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        flex-wrap: wrap;
    }
    .source-snippet {
        display: block;
        margin-top: 0.4rem;
        font-style: italic;
        color: #D4D4D8;
        font-size: 0.88rem;
        line-height: 1.5;
    }

    /* Framed PDF Viewer Bezel */
    .pdf-bezel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        background: #14141A;
        border: 1px solid #27272A;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.7rem;
        font-size: 0.95rem;
    }
    .pdf-page-chip {
        background: #27272A;
        color: #FAFAFA;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.84rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 7px;
    }

    /* Inputs */
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] > div > div {
        background-color: #14141A !important;
        border-color: #2E2E36 !important;
        border-radius: 10px !important;
        color: #FAFAFA !important;
        font-size: 0.98rem !important;
        min-height: 44px !important;
    }

    /* ─── Step 3: Policy Diff Matrix Cards & Alert Banners ─── */
    .diff-alert {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0 1rem 0;
        border: 1px solid #27272A;
    }
    .diff-alert.override {
        background: rgba(245, 158, 11, 0.11);
        border-color: rgba(245, 158, 11, 0.45);
        border-left: 4px solid #F59E0B;
    }
    .diff-alert.conflict {
        background: rgba(244, 63, 94, 0.11);
        border-color: rgba(244, 63, 94, 0.45);
        border-left: 4px solid #F43F5E;
    }
    .diff-alert-title {
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .diff-alert ul {
        margin: 0.25rem 0 0 1.2rem;
        padding: 0;
        font-size: 0.94rem;
        line-height: 1.55;
        color: #F4F4F5;
    }
    .diff-card {
        background: #13131A;
        border: 1px solid #27272A;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.55rem;
    }
    .diff-card-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.65rem;
    }
    .diff-dim {
        font-size: 1.04rem;
        font-weight: 700;
        color: #FAFAFA;
    }
    .diff-cat {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #A1A1AA;
        margin-right: 0.55rem;
    }
    .diff-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
        margin-bottom: 0.65rem;
    }
    .diff-cell {
        background: #0D0D12;
        border: 1px solid #23232C;
        border-radius: 9px;
        padding: 0.7rem 0.85rem;
    }
    .diff-cell-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.78rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #A1A1AA;
        margin-bottom: 0.3rem;
    }
    .diff-cell-val {
        font-size: 0.96rem;
        color: #F4F4F5;
        line-height: 1.45;
    }
    .diff-impact {
        font-size: 0.89rem;
        color: #D4D4D8;
        padding-top: 0.5rem;
        border-top: 1px solid #23232C;
        line-height: 1.45;
    }

    /* ─── Step 4: Claim Eligibility Verdict & Reasoning Cards ─── */
    .verdict-banner {
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        margin: 0.75rem 0 0.85rem 0;
        border: 1px solid #27272A;
    }
    .verdict-banner.covered {
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.14) 0%, #111516 100%);
        border-color: rgba(20, 184, 166, 0.45);
        border-left: 5px solid #14B8A6;
    }
    .verdict-banner.excluded {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.14) 0%, #161114 100%);
        border-color: rgba(244, 63, 94, 0.45);
        border-left: 5px solid #F43F5E;
    }
    .verdict-banner.conditional {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.14) 0%, #161410 100%);
        border-color: rgba(245, 158, 11, 0.45);
        border-left: 5px solid #F59E0B;
    }
    .verdict-top {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.65rem;
    }
    .verdict-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        text-transform: uppercase;
    }
    .verdict-rationale {
        font-size: 1rem;
        line-height: 1.55;
        color: #F4F4F5;
        margin-bottom: 0.6rem;
    }
    .verdict-math {
        font-size: 0.9rem;
        color: #D4D4D8;
        background: rgba(9, 9, 11, 0.55);
        border: 1px solid #27272A;
        border-radius: 9px;
        padding: 0.6rem 0.85rem;
        margin-top: 0.4rem;
    }
    .audit-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        color: #D4D4D8;
    }
    .audit-chip {
        background: #18181F;
        border: 1px solid #2E2E36;
        padding: 0.2rem 0.55rem;
        border-radius: 7px;
    }
    .reason-card {
        background: #13131A;
        border: 1px solid #27272A;
        border-left: 4px solid #14B8A6;
        border-radius: 11px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.45rem;
    }
    .excl-card {
        background: rgba(244, 63, 94, 0.08);
        border: 1px solid rgba(244, 63, 94, 0.38);
        border-left: 4px solid #F43F5E;
        border-radius: 11px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.45rem;
    }
</style>
"""


# ─── HTML Component Builders ──────────────────────────────────────────────────

def doc_type_badge_html(doc_type: str) -> str:
    bg, fg, _, label = DOC_TYPE_BADGES.get((doc_type or "unknown").lower(), DOC_TYPE_BADGES["unknown"])
    return f'<span class="type-pill" style="background:{bg};color:{fg};">{label}</span>'


def brand_header_html() -> str:
    return (
        '<div class="brand-row">'
        '  <div class="brand-badge">C</div>'
        '  <div>'
        '    <div class="brand-title">ClauseIQ</div>'
        '    <div class="brand-sub">Insurance RAG Workbench</div>'
        '  </div>'
        '</div>'
    )


def status_pill_html(online: bool, num_docs: int = 0, num_chunks: int = 0) -> str:
    if online:
        return (
            f'<div class="status-pill">'
            f'  <span class="status-dot"></span>'
            f'  <span>RAG Active · {num_docs} docs · {num_chunks} chunks</span>'
            f'</div>'
        )
    return (
        '<div class="status-pill offline">'
        '  <span class="status-dot"></span>'
        '  <span>Backend offline</span>'
        '</div>'
    )


def hero_header_html(num_docs: int, num_chunks: int) -> str:
    return (
        '<div class="hero-bar">'
        '  <div>'
        '    <div class="hero-title">Policy Intelligence Workspace</div>'
        f'   <div class="hero-sub">Grounded Q&amp;A, visual clause highlighting &amp; live telemetry across {num_docs} documents ({num_chunks} chunks).</div>'
        '  </div>'
        '  <div class="pipeline-flow">'
        '    <span class="flow-node">MiniLM-L6</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node">FAISS IP</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node">Cross-Encoder</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node teal">Gemini Flash</span>'
        '  </div>'
        '</div>'
    )


def corpus_breakdown_html(docs: list[dict]) -> str:
    counts = {"policy": 0, "endorsement": 0, "exclusion": 0, "claim": 0}
    for d in docs:
        dt = (d.get("doc_type") or "unknown").lower()
        if dt in counts:
            counts[dt] += 1
    total = max(sum(counts.values()), 1)
    segs = []
    legend = []
    for dt, cnt in counts.items():
        _, fg, solid, label = DOC_TYPE_BADGES[dt]
        pct = (cnt / total) * 100
        if cnt > 0:
            segs.append(f'<div style="width:{pct:.1f}%;background:{solid};"></div>')
        legend.append(
            f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:3px;'
            f'background:{solid};margin-right:5px;"></span>{label.title()}: <b>{cnt}</b></span>'
        )
    return (
        '<div class="corpus-bar-wrap">'
        '  <div style="font-size:0.84rem;font-weight:600;color:#E4E4E7;">Corpus Mix by Document Type</div>'
        f'  <div class="corpus-bar-track">{"".join(segs)}</div>'
        f'  <div class="corpus-legend">{"".join(legend)}</div>'
        '</div>'
    )


def assistant_header_html(online: bool) -> str:
    dot_text = "● RAG Active · Grounded Citations" if online else "○ Start uvicorn to enable live Q&A"
    sub_color = "#2DD4BF" if online else "#FB7185"
    return (
        '<div class="pane-header">'
        '  <div class="pane-header-left">'
        '    <div class="ai-avatar">AI</div>'
        '    <div>'
        '      <div class="pane-title">ClauseIQ Assistant</div>'
        f'      <div class="pane-sub" style="color:{sub_color};">{dot_text}</div>'
        '    </div>'
        '  </div>'
        '</div>'
    )


def user_bubble_html(text: str) -> str:
    return (
        '<div class="chat-user-wrap">'
        f'  <div class="chat-user-bubble">{html.escape(text)}</div>'
        '</div>'
    )


def telemetry_strip_html(meta: dict) -> str:
    timings = meta.get("timings") or {}
    model = html.escape(str(meta.get("model", "—")))
    total_ms = timings.get("total_ms", 0) or 0
    llm_ms = timings.get("llm_ms", 0) or 0
    embed_ms = timings.get("embed_ms", 0) or 0
    rerank_ms = timings.get("rerank_ms", 0) or 0
    p_tok = meta.get("prompt_tokens", 0) or 0
    c_tok = meta.get("completion_tokens", 0) or 0
    top = meta.get("top_rerank_score")
    score_cls = "t-score low" if (top is not None and top < 0) else "t-score"
    score_txt = f"★ {top:.2f}" if top is not None else "★ —"

    return (
        '<div class="telemetry-strip">'
        f'  <span class="t-model">{model}</span>'
        f'  <span>⚡ {total_ms / 1000:.2f}s</span>'
        f'  <span>LLM {llm_ms / 1000:.2f}s</span>'
        f'  <span>retr {(embed_ms + rerank_ms):.0f}ms</span>'
        f'  <span>{p_tok:,}/{c_tok:,} tok</span>'
        f'  <span class="{score_cls}">{score_txt}</span>'
        '</div>'
    )


def source_card_html(source: dict, is_active: bool = False) -> str:
    score_val = source.get("score", 0) or 0
    doc = html.escape(str(source.get("document", "")))
    page = source.get("page", 1)
    badge = doc_type_badge_html(source.get("doc_type", "unknown"))
    snippet = source.get("snippet")
    snippet_html = (
        f'<span class="source-snippet">“{html.escape(snippet)}”</span>' if snippet else ""
    )
    active_cls = " active" if is_active else ""
    return (
        f'<div class="source-card{active_cls}">'
        '  <div class="source-head">'
        f'    <span>{badge} &nbsp;<b>{doc}</b></span>'
        f'    <span style="font-family:monospace;font-size:0.84rem;color:#A1A1AA;">Page {page} · {score_val:.2f}</span>'
        '  </div>'
        f'  {snippet_html}'
        '</div>'
    )


def kb_doc_row_html(doc: dict) -> str:
    name = html.escape(str(doc.get("document", "")))
    badge = doc_type_badge_html(doc.get("doc_type", "unknown"))
    pages = doc.get("num_pages", 0)
    chunks = doc.get("num_chunks", 0)
    return (
        '<div class="kb-row">'
        '  <div style="min-width:0;flex:1;">'
        f'    <div class="kb-name">📄 {name}.pdf</div>'
        f'    <div class="kb-meta">{badge} &nbsp; {pages} pages · {chunks} chunks</div>'
        '  </div>'
        '  <span class="indexed-pill">Indexed</span>'
        '</div>'
    )


def kpi_card_html(label: str, value: str, accent: str = "", sub: str = "") -> str:
    cls = f"kpi-value {accent}".strip()
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    return (
        '<div class="kpi-card">'
        f'  <div class="kpi-label">{html.escape(label)}</div>'
        f'  <div class="{cls}">{html.escape(value)}</div>'
        f'  {sub_html}'
        '</div>'
    )


DIFF_STATUS_STYLES = {
    "endorsement_override": ("rgba(245, 158, 11, 0.20)", "#FBBF24", "#F59E0B", "ENDORSEMENT OVERRIDE"),
    "conflict": ("rgba(244, 63, 94, 0.20)", "#FB7185", "#F43F5E", "CLAUSE CONFLICT"),
    "difference": ("rgba(99, 102, 241, 0.20)", "#A5B4FC", "#6366F1", "DIFFERENCE"),
    "match": ("rgba(20, 184, 166, 0.18)", "#2DD4BF", "#14B8A6", "MATCH"),
    "only_in_a": ("rgba(161, 161, 170, 0.18)", "#D4D4D8", "#71717A", "ONLY IN DOC A"),
    "only_in_b": ("rgba(161, 161, 170, 0.18)", "#D4D4D8", "#71717A", "ONLY IN DOC B"),
}


def compare_alert_html(has_override: bool, has_conflict: bool, alerts: list[str]) -> str:
    if not (has_override or has_conflict or alerts):
        return ""
    cls = "conflict" if has_conflict else "override"
    color = "#FB7185" if has_conflict else "#FBBF24"
    if has_conflict and has_override:
        title = "⚠️ Endorsement Overrides & Clause Conflicts Detected"
    elif has_conflict:
        title = "🚨 Direct Clause Conflict Detected"
    else:
        title = "⚡ Endorsement Override Detected — Rider Terms Supersede Base Policy"
    items = "".join(f"<li>{html.escape(a)}</li>" for a in alerts)
    list_html = f"<ul>{items}</ul>" if items else ""
    return (
        f'<div class="diff-alert {cls}">'
        f'  <div class="diff-alert-title" style="color:{color};">{title}</div>'
        f'  {list_html}'
        '</div>'
    )


def compare_row_card_html(row: dict, doc_a: str, doc_b: str) -> str:
    status = row.get("status", "difference")
    bg, fg, border_col, label = DIFF_STATUS_STYLES.get(status, DIFF_STATUS_STYLES["difference"])
    cat = html.escape(str(row.get("category", "General")))
    dim = html.escape(str(row.get("dimension", "")))
    val_a = html.escape(str(row.get("doc_a_value", "Not specified")))
    val_b = html.escape(str(row.get("doc_b_value", "Not specified")))
    pg_a = f"p.{row['doc_a_page']}" if row.get("doc_a_page") else "—"
    pg_b = f"p.{row['doc_b_page']}" if row.get("doc_b_page") else "—"
    impact = html.escape(str(row.get("impact_note", "")))
    badge = f'<span class="type-pill" style="background:{bg};color:{fg};">{label}</span>'
    return (
        f'<div class="diff-card" style="border-left: 4px solid {border_col};">'
        '  <div class="diff-card-head">'
        f'    <div><span class="diff-cat">{cat}</span><span class="diff-dim">{dim}</span></div>'
        f'    {badge}'
        '  </div>'
        '  <div class="diff-grid">'
        '    <div class="diff-cell">'
        f'      <div class="diff-cell-head"><span>A: {html.escape(doc_a)}</span><span>{pg_a}</span></div>'
        f'      <div class="diff-cell-val">{val_a}</div>'
        '    </div>'
        '    <div class="diff-cell">'
        f'      <div class="diff-cell-head"><span>B: {html.escape(doc_b)}</span><span>{pg_b}</span></div>'
        f'      <div class="diff-cell-val">{val_b}</div>'
        '    </div>'
        '  </div>'
        f'  <div class="diff-impact"><b>Impact:</b> {impact}</div>'
        '</div>'
    )


VERDICT_STYLES = {
    "Covered": ("covered", "rgba(20, 184, 166, 0.22)", "#2DD4BF", "✅ COVERED"),
    "Excluded": ("excluded", "rgba(244, 63, 94, 0.22)", "#FB7185", "🛑 EXCLUDED"),
    "Conditional": ("conditional", "rgba(245, 158, 11, 0.22)", "#FBBF24", "⚠️ CONDITIONAL"),
}

STEP_TYPE_LABELS = {
    "base_coverage": ("rgba(99, 102, 241, 0.18)", "#A5B4FC", "#6366F1", "BASE COVERAGE"),
    "endorsement_check": ("rgba(245, 158, 11, 0.18)", "#FBBF24", "#F59E0B", "ENDORSEMENT"),
    "waiting_period": ("rgba(168, 85, 247, 0.18)", "#D8B4FE", "#A855F7", "WAITING PERIOD"),
    "exclusion_audit": ("rgba(244, 63, 94, 0.18)", "#FB7185", "#F43F5E", "EXCLUSION AUDIT"),
    "financial_terms": ("rgba(20, 184, 166, 0.18)", "#2DD4BF", "#14B8A6", "FINANCIAL TERMS"),
    "filing_requirements": ("rgba(14, 165, 233, 0.18)", "#7DD3FC", "#0EA5E9", "FILING RULES"),
}

EXCLUSION_SEV_STYLES = {
    "blocks_entire_claim": ("rgba(244, 63, 94, 0.24)", "#FB7185", "BLOCKS ENTIRE CLAIM"),
    "blocks_partial_items": ("rgba(245, 158, 11, 0.24)", "#FBBF24", "BLOCKS PARTIAL ITEMS"),
    "potential_watchout": ("rgba(161, 161, 170, 0.22)", "#E4E4E7", "WATCHOUT"),
}


def verdict_banner_html(result: dict) -> str:
    verdict = result.get("verdict", "Conditional")
    cls, pill_bg, pill_fg, label = VERDICT_STYLES.get(verdict, VERDICT_STYLES["Conditional"])
    rationale = html.escape(str(result.get("verdict_rationale", "")))
    policy = html.escape(str(result.get("applicable_policy", "Unspecified")))
    endorsements = result.get("applicable_endorsements") or []
    endorse_txt = ", ".join(html.escape(str(e)) for e in endorsements) if endorsements else "None applied"
    math_note = html.escape(str(result.get("estimated_net_payout_note", "")))

    counts = result.get("retrieved_counts_by_type") or {}
    audit_html = (
        '<div class="audit-chips">'
        f'  <span class="audit-chip">Policy: {counts.get("policy", 0)}</span>'
        f'  <span class="audit-chip">Endorsement: {counts.get("endorsement", 0)}</span>'
        f'  <span class="audit-chip">Exclusion: {counts.get("exclusion", 0)}</span>'
        f'  <span class="audit-chip">Claim Rules: {counts.get("claim", 0)}</span>'
        '</div>'
    )
    math_html = f'<div class="verdict-math"><b>💰 Payout Estimate:</b> {math_note}</div>' if math_note else ""
    return (
        f'<div class="verdict-banner {cls}">'
        '  <div class="verdict-top">'
        f'    <span class="verdict-pill" style="background:{pill_bg};color:{pill_fg};">{label}</span>'
        f'    {audit_html}'
        '  </div>'
        f'  <div class="verdict-rationale">{rationale}</div>'
        f'  <div style="font-size:0.86rem;color:#A1A1AA;"><b>Policy:</b> {policy} &nbsp;·&nbsp; <b>Endorsements:</b> {endorse_txt}</div>'
        f'  {math_html}'
        '</div>'
    )


def exclusion_card_html(excl: dict) -> str:
    name = html.escape(str(excl.get("exclusion_name", "Exclusion")))
    sev = excl.get("severity", "blocks_partial_items")
    bg, fg, sev_label = EXCLUSION_SEV_STYLES.get(sev, EXCLUSION_SEV_STYLES["blocks_partial_items"])
    doc = html.escape(str(excl.get("document", "")))
    page = excl.get("page", 1)
    quote = html.escape(str(excl.get("quote", "")))
    expl = html.escape(str(excl.get("explanation", "")))
    quote_html = f'<span class="source-snippet">“{quote}”</span>' if quote else ""
    return (
        '<div class="excl-card">'
        '  <div class="diff-card-head" style="margin-bottom:0.35rem;">'
        f'    <span class="diff-dim">🚫 {name}</span>'
        f'    <span class="type-pill" style="background:{bg};color:{fg};">{sev_label}</span>'
        '  </div>'
        f'  <div style="font-size:0.93rem;color:#F4F4F5;line-height:1.45;">{expl}</div>'
        f'  {quote_html}'
        f'  <div style="margin-top:0.4rem;font-family:monospace;font-size:0.80rem;color:#A1A1AA;">📄 {doc} · Page {page}</div>'
        '</div>'
    )


def reasoning_step_card_html(idx: int, step: dict) -> str:
    st_type = step.get("step_type", "base_coverage")
    bg, fg, border_col, label = STEP_TYPE_LABELS.get(st_type, STEP_TYPE_LABELS["base_coverage"])
    title = html.escape(str(step.get("title", "")))
    finding = html.escape(str(step.get("finding", "")))
    doc = html.escape(str(step.get("document", "")))
    page = step.get("page", 1)
    quote = html.escape(str(step.get("quote", "")))
    quote_html = f'<span class="source-snippet">“{quote}”</span>' if quote else ""
    return (
        f'<div class="reason-card" style="border-left-color:{border_col};">'
        '  <div class="diff-card-head" style="margin-bottom:0.35rem;">'
        f'    <span><span class="type-pill" style="background:{bg};color:{fg};margin-right:0.5rem;">{idx}. {label}</span>'
        f'    <span class="diff-dim">{title}</span></span>'
        f'    <span style="font-family:monospace;font-size:0.82rem;color:#A1A1AA;">{doc} · p.{page}</span>'
        '  </div>'
        f'  <div style="font-size:0.94rem;color:#F4F4F5;line-height:1.5;">{finding}</div>'
        f'  {quote_html}'
        '</div>'
    )
