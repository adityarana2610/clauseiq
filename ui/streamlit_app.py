"""
ClauseIQ — Streamlit UI (Obsidian & Teal 3-Zone Workspace)
Upload insurance PDFs, inspect Knowledge Base & highlighted PDF citations,
chat with the RAG assistant (streamed answers), and monitor observability.

Run with:
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

# Ensure `ui/styles.py` imports cleanly whether launched from repo root or ui/
_UI_DIR = str(Path(__file__).resolve().parent)
if _UI_DIR not in sys.path:
    sys.path.insert(0, _UI_DIR)

from styles import (  # noqa: E402
    CUSTOM_CSS,
    assistant_header_html,
    brand_header_html,
    compare_alert_html,
    compare_row_card_html,
    corpus_breakdown_html,
    doc_type_badge_html,
    exclusion_card_html,
    hero_header_html,
    kb_doc_row_html,
    kpi_card_html,
    reasoning_step_card_html,
    source_card_html,
    status_pill_html,
    telemetry_strip_html,
    user_bubble_html,
    verdict_banner_html,
)

# ─── Config ───────────────────────────────────────────────────────────────────

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DOC_TYPES = ["policy", "endorsement", "claim", "exclusion"]
SAMPLE_SCENARIOS = [
    ("DEDUCTIBLE CHECK", "What is the deductible for flood damage?"),
    ("WAITING PERIOD", "How long is the waiting period for the flood endorsement?"),
    ("EXCLUSION AUDIT", "What exclusions apply to home policies?"),
]
COMPARE_PRESETS = [
    (
        "ENDORSEMENT OVERRIDE",
        "Home Standard vs. Flood Endorsement",
        "policy_home_standard_001",
        "endorsement_flood_addon_001",
    ),
    (
        "TIER UPGRADE DIFF",
        "Home Standard vs. Home Premium",
        "policy_home_standard_001",
        "policy_home_premium_002",
    ),
    (
        "MOTOR COVERAGE DIFF",
        "Motor Basic vs. Motor Comprehensive",
        "policy_motor_basic_001",
        "policy_motor_comprehensive_002",
    ),
]
CLAIM_PRESETS = [
    (
        "CONDITIONAL · FLOOD + MOLD",
        "Flood structural damage + mold + hotel",
        (
            "Policyholder with the Premium Homeowners Policy and Flood Endorsement purchased "
            "45 days ago experienced basement flooding causing $35,000 in structural wall repairs, "
            "$12,000 in toxic mold remediation, and $3,000 in temporary hotel accommodation. "
            "Reported within 24 hours."
        ),
        "policy_home_premium_002",
        ["endorsement_flood_addon_001"],
    ),
    (
        "EXCLUDED · PEST INFESTATION",
        "Termite & rodent beam damage",
        (
            "Standard Homeowners policyholder discovered $18,000 of structural beam damage in the "
            "attic caused by termites and rodents, and reported the loss 5 days after discovery."
        ),
        "policy_home_standard_001",
        [],
    ),
    (
        "COVERED · COMPREHENSIVE AUTO",
        "Collision + glass + towing + rental",
        (
            "Comprehensive Auto policyholder slid into a guard rail during a rainstorm causing "
            "$6,500 in body collision damage, a cracked windshield ($450), a $180 towing bill, "
            "and needs a rental car for 10 days at $55/day. Reported within 12 hours."
        ),
        "policy_motor_comprehensive_002",
        [],
    ),
]

# Bypass system HTTP proxies for local backend calls (avoids VPN/proxy interference on Windows)
_http = requests.Session()
if any(host in API_URL for host in ("127.0.0.1", "localhost")):
    _http.trust_env = False

st.set_page_config(
    page_title="ClauseIQ — Insurance Policy RAG",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─── Session State Init ───────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "nav": "workspace",           # "workspace" | "compare" | "observability"
        "left_mode": "kb",            # "kb" | "viewer"
        "messages": [],               # list of {role, content, sources, meta, error}
        "citation": None,             # {document, page, source_page, snippet, chunk_id}
        "pending_prompt": None,       # set by quick-prompt chips
        "stream_mode": True,
        "compare_doc_a": None,
        "compare_doc_b": None,
        "compare_result": None,       # response dict from POST /compare
        "compare_preview": None,      # {document, page, source_page, quote}
        "claim_result": None,         # response dict from POST /check-claim
        "claim_preview": None,        # {document, page, source_page, quote}
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ─── Backend Helpers ──────────────────────────────────────────────────────────

def iter_sse(response: requests.Response):
    """Parse a text/event-stream response into (event, data_dict) tuples."""
    event, data_lines = "message", []
    for raw in response.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        line = raw.rstrip("\r")
        if line == "":
            if data_lines:
                yield event, json.loads("\n".join(data_lines))
            event, data_lines = "message", []
        elif line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].lstrip())
    if data_lines:
        yield event, json.loads("\n".join(data_lines))


def fetch_health() -> tuple[bool, dict, str | None]:
    try:
        r = _http.get(f"{API_URL}/health", timeout=15)
        if r.status_code == 200:
            return True, r.json(), None
        return False, {}, f"HTTP {r.status_code}"
    except Exception as e:
        return False, {}, type(e).__name__


def fetch_documents() -> list[dict]:
    try:
        r = _http.get(f"{API_URL}/documents", timeout=10)
        if r.status_code == 200:
            return r.json().get("documents", [])
    except Exception:
        pass
    return []


@st.cache_data(show_spinner=False, max_entries=64, ttl=600)
def fetch_page_image(document: str, page: int, highlight: str | None, dpi: int = 135):
    """Fetch a (highlighted) page PNG from the backend. Returns (png, matches, pages)."""
    params = {"dpi": dpi}
    if highlight:
        params["highlight"] = highlight[:1000]
    resp = _http.get(
        f"{API_URL}/documents/{quote(document, safe='')}/page/{page}",
        params=params,
        timeout=30,
    )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"{resp.status_code}: {detail}")
    return (
        resp.content,
        int(resp.headers.get("X-Highlight-Matches", 0)),
        int(resp.headers.get("X-Page-Count", page)),
    )


# ─── UI Callbacks ─────────────────────────────────────────────────────────────

def _set_nav(target: str) -> None:
    st.session_state.nav = target


def _select_citation(source: dict) -> None:
    st.session_state.citation = {
        "document": source["document"],
        "page": int(source["page"]),
        "source_page": int(source["page"]),
        "snippet": source.get("snippet") or "",
        "chunk_id": source.get("chunk_id"),
    }
    st.session_state.left_mode = "viewer"


def _open_doc_preview(document: str) -> None:
    st.session_state.citation = {
        "document": document,
        "page": 1,
        "source_page": 1,
        "snippet": "",
        "chunk_id": None,
    }
    st.session_state.left_mode = "viewer"


def _shift_page(delta: int) -> None:
    cit = st.session_state.get("citation")
    if cit:
        cit["page"] = max(1, cit["page"] + delta)


def _show_kb() -> None:
    st.session_state.left_mode = "kb"


def _clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.citation = None
    st.session_state.left_mode = "kb"


def _queue_prompt(prompt_text: str) -> None:
    st.session_state.pending_prompt = prompt_text


def _apply_compare_preset(doc_a: str, doc_b: str) -> None:
    st.session_state.compare_doc_a = doc_a
    st.session_state.compare_doc_b = doc_b
    st.session_state.cmp_sel_a = doc_a
    st.session_state.cmp_sel_b = doc_b
    st.session_state.compare_preview = None


def _open_compare_pdf(document: str, page: int, quote: str) -> None:
    st.session_state.compare_preview = {
        "document": document,
        "page": int(page),
        "source_page": int(page),
        "quote": quote or "",
    }


def _shift_compare_page(delta: int) -> None:
    prev = st.session_state.get("compare_preview")
    if prev:
        prev["page"] = max(1, prev["page"] + delta)


def _close_compare_pdf() -> None:
    st.session_state.compare_preview = None


def _apply_claim_preset(scenario: str, policy_doc: str, endorse_docs: list[str], valid_policies: list[str], valid_endorse: list[str]) -> None:
    st.session_state.claim_scenario_input = scenario
    st.session_state.claim_policy_sel = policy_doc if policy_doc in valid_policies else "Auto-detect"
    st.session_state.claim_endorse_ms = [e for e in endorse_docs if e in valid_endorse]
    st.session_state.claim_preview = None


def _open_claim_pdf(document: str, page: int, quote: str) -> None:
    st.session_state.claim_preview = {
        "document": document,
        "page": int(page),
        "source_page": int(page),
        "quote": quote or "",
    }


def _shift_claim_page(delta: int) -> None:
    prev = st.session_state.get("claim_preview")
    if prev:
        prev["page"] = max(1, prev["page"] + delta)


def _close_claim_pdf() -> None:
    st.session_state.claim_preview = None


# ─── Sidebar Rail (Zone 1) ────────────────────────────────────────────────────

backend_ok, health_data, health_err = fetch_health()
indexed_docs = fetch_documents() if backend_ok else []

with st.sidebar:
    st.markdown(brand_header_html(), unsafe_allow_html=True)
    st.markdown(
        status_pill_html(
            backend_ok,
            health_data.get("num_documents", 0),
            health_data.get("num_chunks", 0),
        ),
        unsafe_allow_html=True,
    )
    if not backend_ok:
        st.caption(
            f"Disconnected ({health_err}). Run: "
            "`uvicorn app.api.main:app --reload --reload-dir app`"
        )

    st.markdown('<div class="rail-section">Workspace</div>', unsafe_allow_html=True)
    st.button(
        "💬  Knowledge & Assistant",
        type="primary" if st.session_state.nav == "workspace" else "secondary",
        on_click=_set_nav,
        args=("workspace",),
        width="stretch",
        key="nav_workspace",
    )
    st.button(
        "⚖️  Compare Policies",
        type="primary" if st.session_state.nav == "compare" else "secondary",
        on_click=_set_nav,
        args=("compare",),
        width="stretch",
        key="nav_compare",
    )
    st.button(
        "🛡️  Claim Checker",
        type="primary" if st.session_state.nav == "claim" else "secondary",
        on_click=_set_nav,
        args=("claim",),
        width="stretch",
        key="nav_claim",
    )
    st.button(
        "📊  Observability",
        type="primary" if st.session_state.nav == "observability" else "secondary",
        on_click=_set_nav,
        args=("observability",),
        width="stretch",
        key="nav_obs",
    )

    st.markdown('<div class="rail-section">Retrieval Scope</div>', unsafe_allow_html=True)
    filter_doc_type = st.selectbox(
        "Document type",
        ["All"] + DOC_TYPES,
        label_visibility="collapsed",
        key="filter_doc_type_sel",
    )
    doc_names = ["All documents"] + sorted({d["document"] for d in indexed_docs})
    filter_doc_sel = st.selectbox(
        "Specific document",
        doc_names,
        label_visibility="collapsed",
        key="filter_doc_sel",
    )

    filter_doc_type_val = None if filter_doc_type == "All" else filter_doc_type
    filter_document_val = None if filter_doc_sel == "All documents" else filter_doc_sel

    st.markdown('<div class="rail-section">Settings</div>', unsafe_allow_html=True)
    st.session_state.stream_mode = st.toggle(
        "⚡ Stream responses", value=st.session_state.stream_mode, key="stream_toggle"
    )
    st.caption("Local FAISS + MiniLM · Gemini Free Tier")


# ─── Render Helpers ───────────────────────────────────────────────────────────

def render_sources_list(sources: list[dict], msg_idx: int) -> None:
    if not sources:
        return
    active = st.session_state.get("citation") or {}
    viewing = st.session_state.left_mode == "viewer"
    with st.expander(f"📎 Sources ({len(sources)} clauses)", expanded=(msg_idx == len(st.session_state.messages) - 1)):
        for i, source in enumerate(sources):
            is_active = (
                viewing
                and active.get("document") == source["document"]
                and active.get("source_page") == source["page"]
                and active.get("chunk_id") == source.get("chunk_id")
            )
            st.markdown(source_card_html(source, is_active=is_active), unsafe_allow_html=True)
            st.button(
                f"🔍 View page {source['page']}" + (" · open" if is_active else ""),
                key=f"src_m{msg_idx}_i{i}_{source.get('chunk_id') or source['document']}",
                on_click=_select_citation,
                args=(source,),
                disabled=is_active,
            )


def render_kb_pane(docs: list[dict]) -> None:
    """Zone 2A: Upload Knowledge dropzone + Knowledge Base file table."""
    st.markdown("#### Upload Knowledge")
    uploaded_file = st.file_uploader(
        "Click to upload or drag and drop a policy PDF",
        type=["pdf"],
        label_visibility="collapsed",
        key="kb_uploader",
    )
    up_c1, up_c2 = st.columns([1.15, 1.0])
    with up_c1:
        upload_doc_type = st.selectbox(
            "Doc type",
            ["auto"] + DOC_TYPES,
            label_visibility="collapsed",
            help="'auto' infers doc type from filename (e.g. policy_*.pdf).",
            key="kb_doc_type",
        )
    with up_c2:
        ingest_clicked = st.button(
            "+ Add New PDF",
            type="primary",
            disabled=uploaded_file is None,
            width="stretch",
            key="kb_ingest_btn",
        )

    if uploaded_file is not None and ingest_clicked:
        with st.spinner(f"Indexing {uploaded_file.name}..."):
            try:
                resp = _http.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    data={"doc_type": upload_doc_type},
                    timeout=300,
                )
                if resp.status_code == 200:
                    s = resp.json()["summary"]
                    st.success(
                        f"Indexed **{uploaded_file.name}** ({s.get('doc_type')}, "
                        f"{s.get('num_chunks')} chunks)."
                    )
                    fetch_page_image.clear()
                    st.rerun()
                else:
                    st.error(f"Upload failed: {resp.text}")
            except Exception as e:
                st.error(f"Upload error: {e}")

    # Knowledge Base Header + Corpus Breakdown Artefact
    kb_h1, kb_h2 = st.columns([2, 1])
    with kb_h1:
        st.markdown(f"### Knowledge Base &nbsp; `{len(docs)}`")
    with kb_h2:
        if st.session_state.citation:
            st.button(
                "📑 Open Citation",
                on_click=lambda: setattr(st.session_state, "left_mode", "viewer"),
                width="stretch",
                key="reopen_cit_btn",
            )

    if docs:
        st.markdown(corpus_breakdown_html(docs), unsafe_allow_html=True)

    kb_search = st.text_input(
        "Filter files",
        placeholder="Filter documents by name or type...",
        label_visibility="collapsed",
        key="kb_filter_input",
    )

    filtered = docs
    if kb_search.strip():
        q = kb_search.strip().lower()
        filtered = [
            d for d in docs
            if q in d["document"].lower() or q in d["doc_type"].lower()
        ]

    if not filtered:
        st.info("No matching documents indexed yet. Drop a PDF above to ingest.")
        return

    for doc in filtered:
        r_col, btn_col = st.columns([5.2, 1.1])
        with r_col:
            st.markdown(kb_doc_row_html(doc), unsafe_allow_html=True)
        with btn_col:
            st.button(
                "View",
                key=f"kb_view_{doc['document']}",
                on_click=_open_doc_preview,
                args=(doc["document"],),
                disabled=not doc.get("pdf_available", True),
                width="stretch",
            )


def render_viewer_pane() -> None:
    """Zone 2B: Framed Highlighted PDF Citation Viewer."""
    cit = st.session_state.get("citation")
    if not cit:
        st.session_state.left_mode = "kb"
        render_kb_pane(indexed_docs)
        return

    on_source_page = cit["page"] == cit["source_page"]
    highlight = cit["snippet"] if (on_source_page and cit["snippet"]) else None

    try:
        png, matches, total = fetch_page_image(cit["document"], cit["page"], highlight)
    except Exception as e:
        st.error(f"Could not render page: {e}")
        st.button("← Back to Knowledge Base", on_click=_show_kb, key="viewer_err_back")
        return

    st.markdown(
        '<div class="pdf-bezel-header">'
        f'  <span>📑 <b>{html.escape(cit["document"])}.pdf</b></span>'
        f'  <span class="pdf-page-chip">Page {cit["page"]} / {total}</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    nav = st.columns([1.4, 1, 1])
    nav[0].button("← Knowledge", on_click=_show_kb, width="stretch", key="pdf_back_kb")
    nav[1].button(
        "◀ Prev", on_click=_shift_page, args=(-1,),
        disabled=cit["page"] <= 1, width="stretch", key="pdf_prev",
    )
    nav[2].button(
        "Next ▶", on_click=_shift_page, args=(1,),
        disabled=cit["page"] >= total, width="stretch", key="pdf_next",
    )

    if on_source_page and highlight:
        if matches:
            st.caption(f"✨ {matches} highlighted region(s) matched on page {cit['page']}")
        else:
            st.caption("⚠️ Exact snippet not located on this page.")
    elif not on_source_page and cit["snippet"]:
        st.caption(f"Cited clause is highlighted on page {cit['source_page']}.")

    st.image(png, width="stretch")


def run_query(question: str, stream_slot) -> None:
    """Execute a RAG query (streaming or standard) and append to chat history."""
    payload = {
        "question": question,
        "filter_doc_type": filter_doc_type_val,
        "filter_document": filter_document_val,
    }
    st.session_state.messages.append({"role": "user", "content": question})

    try:
        if st.session_state.stream_mode:
            state = {"sources": [], "done": {}, "error": None}

            def token_gen():
                with _http.post(
                    f"{API_URL}/ask/stream", json=payload, stream=True, timeout=120
                ) as resp:
                    if resp.status_code != 200:
                        try:
                            state["error"] = resp.json().get("detail", resp.text)
                        except ValueError:
                            state["error"] = resp.text
                        return
                    for event, data in iter_sse(resp):
                        if event == "sources":
                            state["sources"] = data.get("sources", [])
                        elif event == "token":
                            yield data.get("text", "")
                        elif event == "done":
                            state["done"] = data
                        elif event == "error":
                            state["error"] = data.get("detail", "Unknown error")

            with stream_slot.container():
                st.markdown(user_bubble_html(question), unsafe_allow_html=True)
                with st.spinner("Retrieving & reranking policy clauses..."):
                    streamed = st.write_stream(token_gen())

            answer = state["done"].get("answer") or (streamed if isinstance(streamed, str) else "")
            sources, meta, err = state["sources"], state["done"], state["error"]
        else:
            with stream_slot.container():
                st.markdown(user_bubble_html(question), unsafe_allow_html=True)
                with st.spinner("Searching documents and generating answer..."):
                    resp = _http.post(f"{API_URL}/ask", json=payload, timeout=120)
            if resp.status_code == 200:
                res = resp.json()
                answer, sources, meta, err = res["answer"], res["sources"], res, None
            else:
                try:
                    err = resp.json().get("detail", resp.text)
                except ValueError:
                    err = resp.text
                answer, sources, meta = "", [], {}

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources, "meta": meta, "error": err}
        )
        if sources and not meta.get("is_refusal") and not err:
            _select_citation(sources[0])
        elif meta.get("is_refusal"):
            st.session_state.left_mode = "kb"

    except requests.exceptions.ConnectionError as e:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "",
                "sources": [],
                "meta": {},
                "error": f"Connection to backend failed ({type(e).__name__}): {e}",
            }
        )
    except Exception as e:
        st.session_state.messages.append(
            {"role": "assistant", "content": "", "sources": [], "meta": {}, "error": str(e)}
        )


# ─── Main View: Workspace (Zones 2 & 3) ───────────────────────────────────────

if st.session_state.nav == "workspace":
    st.markdown(
        hero_header_html(
            health_data.get("num_documents", len(indexed_docs)),
            health_data.get("num_chunks", 0),
        ),
        unsafe_allow_html=True,
    )

    # Top KPI Artefact Strip (makes immediate visual use of full desktop width)
    policy_cnt = sum(1 for d in indexed_docs if d.get("doc_type") == "policy")
    endorse_cnt = sum(1 for d in indexed_docs if d.get("doc_type") == "endorsement")
    excl_claim_cnt = sum(1 for d in indexed_docs if d.get("doc_type") in ("exclusion", "claim"))
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.markdown(kpi_card_html("Base Policies", str(policy_cnt), "indigo", "Home, Health & Motor"), unsafe_allow_html=True)
    k2.markdown(kpi_card_html("Endorsements", str(endorse_cnt), "amber", "Riders & add-on overrides"), unsafe_allow_html=True)
    k3.markdown(kpi_card_html("Exclusions & Claims", str(excl_claim_cnt), "teal", "Schedules & timelines"), unsafe_allow_html=True)
    k4.markdown(
        kpi_card_html(
            "Retrieval Recall@5",
            "97.6%",
            "teal",
            "87.8% R@1 · MRR 0.917",
        ),
        unsafe_allow_html=True,
    )
    st.write("")

    col_left, col_right = st.columns([0.95, 1.2], gap="large")

    # Zone 2: Knowledge Base or Highlighted PDF Viewer
    with col_left:
        if st.session_state.left_mode == "viewer" and st.session_state.citation:
            render_viewer_pane()
        else:
            render_kb_pane(indexed_docs)

    # Zone 3: AI Assistant Chat
    with col_right:
        hdr_l, hdr_r = st.columns([4.5, 1.1])
        with hdr_l:
            st.markdown(assistant_header_html(backend_ok), unsafe_allow_html=True)
        with hdr_r:
            st.button("+ New", on_click=_clear_chat, width="stretch", key="new_chat_btn")

        # Empty-state greeting + rich starter scenario cards
        if not st.session_state.messages:
            st.markdown(
                '<div class="chat-welcome-card">'
                "Hello! I'm <b>ClauseIQ</b> — ready to answer questions grounded strictly in your "
                f"<b>{len(indexed_docs)} indexed policy PDFs</b> with highlighted page citations and "
                "zero-hallucination refusal guardrails."
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown("**Quick Scenarios**")
            s_cols = st.columns(len(SAMPLE_SCENARIOS), gap="medium")
            for idx, (tag, sample) in enumerate(SAMPLE_SCENARIOS):
                with s_cols[idx]:
                    with st.container(border=True):
                        st.markdown(f'<span class="scenario-tag">{tag}</span>', unsafe_allow_html=True)
                        st.markdown(f"**{sample}**")
                        st.button(
                            "Run query →",
                            key=f"chip_{idx}",
                            on_click=_queue_prompt,
                            args=(sample,),
                            width="stretch",
                        )

        # Conversation history
        for idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                st.markdown(user_bubble_html(msg["content"]), unsafe_allow_html=True)
            else:
                if msg.get("error"):
                    st.error(f"Error: {msg['error']}")
                if msg.get("content"):
                    with st.container(border=True):
                        st.markdown(msg["content"])
                meta = msg.get("meta") or {}
                if meta:
                    st.markdown(telemetry_strip_html(meta), unsafe_allow_html=True)
                    if meta.get("is_refusal"):
                        st.warning(
                            "🛑 Refused — this information is not present in the indexed policy documents."
                        )
                render_sources_list(msg.get("sources") or [], msg_idx=idx)

        # Placeholder for live streaming output
        stream_placeholder = st.empty()

        # Chat input bar pinned inside right pane
        with st.form("chat_form", clear_on_submit=True):
            in_col, send_col = st.columns([5.2, 1.0])
            with in_col:
                user_q = st.text_input(
                    "Ask a question",
                    placeholder="Ask a question about your insurance documents...",
                    label_visibility="collapsed",
                    key="chat_text_input",
                )
            with send_col:
                submitted = st.form_submit_button("Send ➤", type="primary", width="stretch")

        st.caption("ClauseIQ answers strictly from indexed documents. Verify critical clauses in the PDF viewer.")

        # Handle either submitted text or clicked starter chip
        prompt_to_run = None
        if submitted and user_q.strip():
            prompt_to_run = user_q.strip()
        elif st.session_state.pending_prompt:
            prompt_to_run = st.session_state.pending_prompt
            st.session_state.pending_prompt = None

        if prompt_to_run:
            run_query(prompt_to_run, stream_placeholder)
            st.rerun()


# ─── Main View: Compare Policies (Step 3) ────────────────────────────────────

elif st.session_state.nav == "compare":
    st.markdown(
        '<div class="hero-bar">'
        '  <div>'
        '    <div class="hero-title">⚖️ Policy &amp; Endorsement Diff Matrix</div>'
        '    <div class="hero-sub">Full-document side-by-side comparison using Gemini structured JSON output — detects endorsement overrides, tier deltas &amp; clause conflicts.</div>'
        '  </div>'
        '  <div class="pipeline-flow">'
        '    <span class="flow-node">All Chunks A+B</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node teal">JSON Schema</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node">Override Audit</span>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )

    all_doc_names = sorted({d["document"] for d in indexed_docs})
    doc_type_map = {d["document"]: d.get("doc_type", "unknown") for d in indexed_docs}

    if len(all_doc_names) < 2:
        st.info("Index at least 2 PDF documents in the Workspace to run a side-by-side comparison.")
    else:
        # 1-Click Presets
        available_presets = [
            p for p in COMPARE_PRESETS if p[2] in all_doc_names and p[3] in all_doc_names
        ]
        if available_presets:
            st.markdown("**Quick Presets**")
            p_cols = st.columns(len(available_presets), gap="medium")
            for idx, (tag, title, pa, pb) in enumerate(available_presets):
                with p_cols[idx]:
                    with st.container(border=True):
                        st.markdown(f'<span class="scenario-tag">{tag}</span>', unsafe_allow_html=True)
                        st.markdown(f"**{title}**")
                        st.button(
                            "Load pair →",
                            key=f"cmp_preset_{idx}",
                            on_click=_apply_compare_preset,
                            args=(pa, pb),
                            width="stretch",
                        )
            st.write("")

        # Sync default selections safely (also initialize selectbox widget keys)
        if st.session_state.get("cmp_sel_a") not in all_doc_names:
            default_a = st.session_state.compare_doc_a if st.session_state.compare_doc_a in all_doc_names else all_doc_names[0]
            st.session_state.cmp_sel_a = default_a
        if st.session_state.get("cmp_sel_b") not in all_doc_names:
            default_b = st.session_state.compare_doc_b if st.session_state.compare_doc_b in all_doc_names else next(
                (d for d in all_doc_names if d != st.session_state.cmp_sel_a), all_doc_names[0]
            )
            st.session_state.cmp_sel_b = default_b

        sel_a, sel_b, sel_focus, sel_btn = st.columns([1.4, 1.4, 1.6, 0.9], gap="medium")
        with sel_a:
            doc_a = st.selectbox(
                "Document A (Base Policy)",
                all_doc_names,
                key="cmp_sel_a",
            )
            st.session_state.compare_doc_a = doc_a
            st.markdown(doc_type_badge_html(doc_type_map.get(doc_a, "unknown")), unsafe_allow_html=True)
        with sel_b:
            doc_b = st.selectbox(
                "Document B (Peer / Endorsement)",
                all_doc_names,
                key="cmp_sel_b",
            )
            st.session_state.compare_doc_b = doc_b
            st.markdown(doc_type_badge_html(doc_type_map.get(doc_b, "unknown")), unsafe_allow_html=True)
        with sel_focus:
            focus_text = st.text_input(
                "Focus area (optional)",
                placeholder="e.g. deductibles, waiting periods, exclusions",
                key="cmp_focus",
            )
        with sel_btn:
            st.write("")
            st.write("")
            run_cmp = st.button(
                "⚖️ Compare",
                type="primary",
                disabled=(doc_a == doc_b),
                width="stretch",
                key="cmp_run_btn",
            )

        if doc_a == doc_b:
            st.warning("Select two different documents to compare.")

        if run_cmp and doc_a != doc_b:
            st.session_state.compare_preview = None
            with st.spinner(f"Comparing {doc_a} vs {doc_b} (full-document structured analysis)..."):
                try:
                    resp = _http.post(
                        f"{API_URL}/compare",
                        json={
                            "doc_a": doc_a,
                            "doc_b": doc_b,
                            "focus": focus_text.strip() or None,
                        },
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        st.session_state.compare_result = resp.json()
                    else:
                        try:
                            detail = resp.json().get("detail", resp.text)
                        except ValueError:
                            detail = resp.text
                        st.error(f"Comparison failed: {detail}")
                except requests.exceptions.ConnectionError as e:
                    st.error(f"Connection to backend failed ({type(e).__name__}): {e}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

        # Render comparison result
        cmp_res = st.session_state.get("compare_result")
        if cmp_res:
            st.divider()
            st.markdown(
                f'<div class="chat-welcome-card">'
                f'<b>Executive Summary ({html.escape(cmp_res["doc_a"])} vs {html.escape(cmp_res["doc_b"])})</b><br/>'
                f'{html.escape(cmp_res["executive_summary"])}'
                f'</div>',
                unsafe_allow_html=True,
            )

            alert_html = compare_alert_html(
                cmp_res.get("has_endorsement_override", False),
                cmp_res.get("has_conflict", False),
                cmp_res.get("override_or_conflict_alerts") or [],
            )
            if alert_html:
                st.markdown(alert_html, unsafe_allow_html=True)

            st.markdown(telemetry_strip_html(cmp_res), unsafe_allow_html=True)

            counts = cmp_res.get("status_counts") or {}
            rows = cmp_res.get("rows") or []
            ck = st.columns(5, gap="medium")
            ck[0].markdown(kpi_card_html("Dimensions", str(len(rows))), unsafe_allow_html=True)
            ck[1].markdown(
                kpi_card_html("Overrides", str(counts.get("endorsement_override", 0)), "amber"),
                unsafe_allow_html=True,
            )
            ck[2].markdown(
                kpi_card_html("Conflicts", str(counts.get("conflict", 0))),
                unsafe_allow_html=True,
            )
            ck[3].markdown(
                kpi_card_html("Differences", str(counts.get("difference", 0)), "indigo"),
                unsafe_allow_html=True,
            )
            ck[4].markdown(
                kpi_card_html("Matches", str(counts.get("match", 0)), "teal"),
                unsafe_allow_html=True,
            )
            st.write("")

            # Filter controls
            f_col, _ = st.columns([2, 3])
            with f_col:
                status_filter = st.selectbox(
                    "Filter rows by status",
                    ["All rows", "Overrides & Conflicts", "Differences", "Matches", "Single-doc only"],
                    key="cmp_row_filter",
                )

            def _row_matches(r: dict) -> bool:
                s = r.get("status")
                if status_filter == "Overrides & Conflicts":
                    return s in ("endorsement_override", "conflict")
                if status_filter == "Differences":
                    return s == "difference"
                if status_filter == "Matches":
                    return s == "match"
                if status_filter == "Single-doc only":
                    return s in ("only_in_a", "only_in_b")
                return True

            shown_rows = [r for r in rows if _row_matches(r)]

            has_pdf_preview = bool(st.session_state.get("compare_preview"))
            if has_pdf_preview:
                m_col, p_col = st.columns([1.25, 0.95], gap="large")
            else:
                m_col, p_col = st.container(), None

            with m_col:
                if not shown_rows:
                    st.info("No comparison rows match the selected status filter.")
                for i, row in enumerate(shown_rows):
                    st.markdown(
                        compare_row_card_html(row, cmp_res["doc_a"], cmp_res["doc_b"]),
                        unsafe_allow_html=True,
                    )
                    b1, b2, _ = st.columns([1.2, 1.2, 2.6])
                    if row.get("doc_a_page"):
                        b1.button(
                            f"🔍 Inspect A · p.{row['doc_a_page']}",
                            key=f"cmp_inspect_a_{i}_{row['dimension'][:20]}",
                            on_click=_open_compare_pdf,
                            args=(cmp_res["doc_a"], row["doc_a_page"], row.get("doc_a_quote") or row.get("doc_a_value", "")),
                            width="stretch",
                        )
                    if row.get("doc_b_page"):
                        b2.button(
                            f"🔍 Inspect B · p.{row['doc_b_page']}",
                            key=f"cmp_inspect_b_{i}_{row['dimension'][:20]}",
                            on_click=_open_compare_pdf,
                            args=(cmp_res["doc_b"], row["doc_b_page"], row.get("doc_b_quote") or row.get("doc_b_value", "")),
                            width="stretch",
                        )

            if p_col is not None:
                with p_col:
                    prev = st.session_state.compare_preview
                    on_src = prev["page"] == prev["source_page"]
                    hl = prev["quote"] if (on_src and prev["quote"]) else None
                    try:
                        png, matches, total = fetch_page_image(prev["document"], prev["page"], hl)
                        st.markdown(
                            '<div class="pdf-bezel-header">'
                            f'  <span>📑 <b>{html.escape(prev["document"])}.pdf</b></span>'
                            f'  <span class="pdf-page-chip">Page {prev["page"]} / {total}</span>'
                            '</div>',
                            unsafe_allow_html=True,
                        )
                        pn = st.columns([1, 1, 1])
                        pn[0].button("◀ Prev", on_click=_shift_compare_page, args=(-1,),
                                     disabled=prev["page"] <= 1, width="stretch", key="cmp_pdf_prev")
                        pn[1].button("Next ▶", on_click=_shift_compare_page, args=(1,),
                                     disabled=prev["page"] >= total, width="stretch", key="cmp_pdf_next")
                        pn[2].button("✖ Close", on_click=_close_compare_pdf,
                                     width="stretch", key="cmp_pdf_close")
                        if on_src and hl:
                            st.caption(
                                f"✨ {matches} highlighted region(s)" if matches
                                else "⚠️ Exact quote not located on page."
                            )
                        st.image(png, width="stretch")
                    except Exception as e:
                        st.error(f"Could not render page: {e}")
                        st.button("✖ Close", on_click=_close_compare_pdf, key="cmp_pdf_err_close")


# ─── Main View: Claim Coverage Eligibility Checker (Step 4) ──────────────────

elif st.session_state.nav == "claim":
    st.markdown(
        '<div class="hero-bar">'
        '  <div>'
        '    <div class="hero-title">🛡️ Structured Claim Eligibility Checker</div>'
        '    <div class="hero-sub">Grouped retrieval across Base Policies, Endorsements, Exclusion Schedules &amp; Claims Manuals — guarantees exclusions and waiting periods are always audited.</div>'
        '  </div>'
        '  <div class="pipeline-flow">'
        '    <span class="flow-node">4-Bucket Retrieval</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node">Cross-Encoder</span><span class="flow-arrow">→</span>'
        '    <span class="flow-node teal">Verdict Schema</span>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )

    policy_docs = sorted({d["document"] for d in indexed_docs if d.get("doc_type") == "policy"})
    endorse_docs = sorted({d["document"] for d in indexed_docs if d.get("doc_type") == "endorsement"})

    if not indexed_docs:
        st.info("Index insurance policy PDFs in the Workspace to run claim eligibility checks.")
    else:
        st.markdown("**Quick Claim Scenarios**")
        cp_cols = st.columns(len(CLAIM_PRESETS), gap="medium")
        for idx, (tag, title, scen, p_doc, e_docs) in enumerate(CLAIM_PRESETS):
            with cp_cols[idx]:
                with st.container(border=True):
                    st.markdown(f'<span class="scenario-tag">{tag}</span>', unsafe_allow_html=True)
                    st.markdown(f"**{title}**")
                    st.button(
                        "Load scenario →",
                        key=f"claim_preset_{idx}",
                        on_click=_apply_claim_preset,
                        args=(scen, p_doc, e_docs, policy_docs, endorse_docs),
                        width="stretch",
                    )
        st.write("")

        # Initialize widget keys cleanly
        if "claim_scenario_input" not in st.session_state:
            st.session_state.claim_scenario_input = ""
        if "claim_policy_sel" not in st.session_state:
            st.session_state.claim_policy_sel = "Auto-detect"
        if "claim_endorse_ms" not in st.session_state:
            st.session_state.claim_endorse_ms = []

        scenario_text = st.text_area(
            "Describe the claim incident (peril, damage breakdown, dollar amounts, days since purchase, notice timing):",
            height=115,
            placeholder="e.g. Basement flooded 45 days after buying Flood Endorsement causing $35,000 structural damage and $12,000 mold remediation...",
            key="claim_scenario_input",
        )

        opt1, opt2, opt3 = st.columns([1.4, 1.8, 1.0], gap="medium")
        with opt1:
            selected_policy = st.selectbox(
                "Base Policy (optional)",
                ["Auto-detect"] + policy_docs,
                key="claim_policy_sel",
            )
        with opt2:
            selected_endorsements = st.multiselect(
                "Attached Endorsements (optional)",
                endorse_docs,
                key="claim_endorse_ms",
                placeholder="Auto-detect across all endorsements",
            )
        with opt3:
            st.write("")
            st.write("")
            run_claim = st.button(
                "🛡️ Evaluate Claim",
                type="primary",
                width="stretch",
                key="claim_run_btn",
            )

        if run_claim:
            if not scenario_text.strip():
                st.warning("Please enter a claim scenario to evaluate.")
            else:
                st.session_state.claim_preview = None
                with st.spinner("Auditing policies, endorsements, exclusions & claim timelines..."):
                    try:
                        resp = _http.post(
                            f"{API_URL}/check-claim",
                            json={
                                "claim_scenario": scenario_text.strip(),
                                "policy_document": None if selected_policy == "Auto-detect" else selected_policy,
                                "endorsement_documents": selected_endorsements or None,
                            },
                            timeout=120,
                        )
                        if resp.status_code == 200:
                            st.session_state.claim_result = resp.json()
                        else:
                            try:
                                detail = resp.json().get("detail", resp.text)
                            except ValueError:
                                detail = resp.text
                            st.error(f"Claim check failed: {detail}")
                    except requests.exceptions.ConnectionError as e:
                        st.error(f"Connection to backend failed ({type(e).__name__}): {e}")
                    except Exception as e:
                        st.error(f"Unexpected error: {e}")

        # Render Claim Eligibility Verdict
        cl_res = st.session_state.get("claim_result")
        if cl_res:
            st.divider()
            st.markdown(verdict_banner_html(cl_res), unsafe_allow_html=True)
            st.markdown(telemetry_strip_html(cl_res), unsafe_allow_html=True)

            wp = cl_res.get("waiting_period_check") or {}
            wp_status = str(wp.get("status", "not_applicable")).replace("_", " ").title()
            wp_accent = "teal" if wp.get("status") == "satisfied" else ("amber" if wp.get("applicable") else "")
            verdict_accent = (
                "teal" if cl_res.get("verdict") == "Covered"
                else ("amber" if cl_res.get("verdict") == "Conditional" else "")
            )

            ck1, ck2, ck3, ck4 = st.columns(4, gap="medium")
            ck1.markdown(
                kpi_card_html("Verdict", str(cl_res.get("verdict", "—")), verdict_accent),
                unsafe_allow_html=True,
            )
            ck2.markdown(
                kpi_card_html("Deductible", str(cl_res.get("deductible", "—")), "amber"),
                unsafe_allow_html=True,
            )
            ck3.markdown(
                kpi_card_html("Payout Cap", str(cl_res.get("payout_cap", "—")), "indigo"),
                unsafe_allow_html=True,
            )
            ck4.markdown(
                kpi_card_html(
                    "Waiting Period",
                    wp_status,
                    wp_accent,
                    str(wp.get("period_required", "")),
                ),
                unsafe_allow_html=True,
            )
            if wp.get("details"):
                st.caption(f"⏱️ Waiting Period Check: {wp['details']}")
            st.write("")

            has_cl_pdf = bool(st.session_state.get("claim_preview"))
            if has_cl_pdf:
                main_c, pdf_c = st.columns([1.25, 0.95], gap="large")
            else:
                main_c, pdf_c = st.container(), None

            with main_c:
                # Triggered Exclusions
                exclusions = cl_res.get("triggered_exclusions") or []
                if exclusions:
                    st.markdown(f"#### 🚫 Triggered Exclusions ({len(exclusions)})")
                    for idx, ex in enumerate(exclusions):
                        st.markdown(exclusion_card_html(ex), unsafe_allow_html=True)
                        if ex.get("document") and ex.get("page"):
                            st.button(
                                f"🔍 Inspect {ex['document']} · p.{ex['page']}",
                                key=f"cl_excl_btn_{idx}_{ex['document'][:18]}",
                                on_click=_open_claim_pdf,
                                args=(ex["document"], ex["page"], ex.get("quote") or ex.get("exclusion_name", "")),
                            )
                    st.write("")

                # Clause-by-Clause Reasoning
                steps = cl_res.get("clause_reasoning") or []
                if steps:
                    st.markdown(f"#### 📑 Clause-by-Clause Reasoning ({len(steps)} checks)")
                    for idx, step in enumerate(steps, 1):
                        st.markdown(reasoning_step_card_html(idx, step), unsafe_allow_html=True)
                        if step.get("document") and step.get("page"):
                            st.button(
                                f"🔍 Inspect {step['document']} · p.{step['page']}",
                                key=f"cl_step_btn_{idx}_{step['document'][:18]}",
                                on_click=_open_claim_pdf,
                                args=(step["document"], step["page"], step.get("quote") or step.get("title", "")),
                            )
                    st.write("")

                # Required Filing Steps & Missing Information
                f_col1, f_col2 = st.columns(2, gap="medium")
                with f_col1:
                    filing = cl_res.get("required_filing_steps") or []
                    with st.container(border=True):
                        st.markdown("**📋 Required Filing Steps & Deadlines**")
                        if filing:
                            for item in filing:
                                st.markdown(f"- {item}")
                        else:
                            st.caption("No specific filing steps extracted.")
                with f_col2:
                    missing = cl_res.get("missing_information") or []
                    with st.container(border=True):
                        st.markdown("**❓ Adjuster Verification / Missing Info**")
                        if missing:
                            for item in missing:
                                st.markdown(f"- {item}")
                        else:
                            st.caption("All required facts were provided in the scenario.")

            if pdf_c is not None:
                with pdf_c:
                    prev = st.session_state.claim_preview
                    on_src = prev["page"] == prev["source_page"]
                    hl = prev["quote"] if (on_src and prev["quote"]) else None
                    try:
                        png, matches, total = fetch_page_image(prev["document"], prev["page"], hl)
                        st.markdown(
                            '<div class="pdf-bezel-header">'
                            f'  <span>📑 <b>{html.escape(prev["document"])}.pdf</b></span>'
                            f'  <span class="pdf-page-chip">Page {prev["page"]} / {total}</span>'
                            '</div>',
                            unsafe_allow_html=True,
                        )
                        pn = st.columns([1, 1, 1])
                        pn[0].button("◀ Prev", on_click=_shift_claim_page, args=(-1,),
                                     disabled=prev["page"] <= 1, width="stretch", key="cl_pdf_prev")
                        pn[1].button("Next ▶", on_click=_shift_claim_page, args=(1,),
                                     disabled=prev["page"] >= total, width="stretch", key="cl_pdf_next")
                        pn[2].button("✖ Close", on_click=_close_claim_pdf,
                                     width="stretch", key="cl_pdf_close")
                        if on_src and hl:
                            st.caption(
                                f"✨ {matches} highlighted region(s)" if matches
                                else "⚠️ Exact quote not located on page."
                            )
                        st.image(png, width="stretch")
                    except Exception as e:
                        st.error(f"Could not render page: {e}")
                        st.button("✖ Close", on_click=_close_claim_pdf, key="cl_pdf_err_close")


# ─── Main View: Observability Dashboard ───────────────────────────────────────

else:
    h1, h2, h3 = st.columns([3.5, 1.5, 0.9])
    with h1:
        st.markdown("### 📊 Query Observability")
        st.caption("Live latency, token, model-fallback, and refusal telemetry from local SQLite.")
    with h2:
        limit = st.slider("Recent queries", 10, 500, 50, step=10)
    with h3:
        st.write("")
        st.button("🔄 Refresh", width="stretch", key="obs_refresh")

    try:
        m_resp = _http.get(f"{API_URL}/metrics", params={"limit": limit}, timeout=10)
        if m_resp.status_code != 200:
            st.error(f"Metrics unavailable: {m_resp.text}")
        else:
            m = m_resp.json()
            if m.get("total_queries", 0) == 0:
                st.info("No queries logged yet. Ask a question in the Workspace view.")
            else:
                k = st.columns(5)
                k[0].markdown(kpi_card_html("Total Queries", str(m["total_queries"]), "teal"), unsafe_allow_html=True)
                k[1].markdown(kpi_card_html("Avg Latency", f"{m['avg_total_ms']:.0f} ms"), unsafe_allow_html=True)
                k[2].markdown(kpi_card_html("P95 Latency", f"{m['p95_total_ms']:.0f} ms", "amber"), unsafe_allow_html=True)
                k[3].markdown(kpi_card_html("Refusal Rate", f"{m['refusal_rate']:.1%}"), unsafe_allow_html=True)
                k[4].markdown(
                    kpi_card_html(
                        "Tokens (in / out)",
                        f"{m['total_prompt_tokens']:,} / {m['total_completion_tokens']:,}",
                    ),
                    unsafe_allow_html=True,
                )

                st.write("")
                c1, c2 = st.columns(2, gap="large")
                with c1:
                    st.markdown("**Avg Latency per Stage (ms)**")
                    stage_df = pd.DataFrame(
                        {
                            "stage": ["embed", "faiss", "rerank", "llm"],
                            "ms": [
                                m["avg_embed_ms"],
                                m["avg_faiss_ms"],
                                m["avg_rerank_ms"],
                                m["avg_llm_ms"],
                            ],
                        }
                    ).set_index("stage")
                    st.bar_chart(stage_df, color="#14B8A6")
                with c2:
                    st.markdown("**Model Usage Breakdown**")
                    model_df = pd.DataFrame(
                        list(m["model_breakdown"].items()), columns=["model", "queries"]
                    ).set_index("model")
                    st.bar_chart(model_df, color="#2DD4BF")
                    a, r = m.get("avg_top_rerank_answered"), m.get("avg_top_rerank_refused")
                    fmt = lambda v: f"{v:.2f}" if v is not None else "—"  # noqa: E731
                    st.caption(f"Avg top rerank score — answered: **{fmt(a)}** · refused: **{fmt(r)}**")

                st.markdown("**Recent Queries**")
                recent = pd.DataFrame(m["recent_queries"])
                if not recent.empty:
                    search = st.text_input("Filter questions", "", placeholder="Search logged questions...")
                    if search:
                        recent = recent[recent["question"].str.contains(search, case=False, na=False)]
                    cols = [
                        "timestamp", "endpoint", "question", "model_used", "total_ms",
                        "embed_ms", "faiss_ms", "rerank_ms", "llm_ms",
                        "prompt_tokens", "completion_tokens", "top_rerank_score", "is_refusal",
                    ]
                    recent["is_refusal"] = recent["is_refusal"].astype(bool)
                    st.dataframe(
                        recent[[c for c in cols if c in recent.columns]],
                        width="stretch",
                        hide_index=True,
                    )
    except requests.exceptions.ConnectionError as e:
        st.error(f"Cannot reach the backend ({type(e).__name__}): {e}")
