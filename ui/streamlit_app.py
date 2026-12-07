"""
ClauseIQ — Streamlit UI
Upload insurance PDFs, ask questions (streamed answers), see citations,
and monitor query observability metrics.

Run with:
    streamlit run ui/streamlit_app.py
"""

import json
import os

import pandas as pd
import requests
import streamlit as st

# ─── Config ───────────────────────────────────────────────────────────────────

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DOC_TYPES = ["policy", "endorsement", "claim", "exclusion"]

# Bypass system HTTP proxies for local backend calls (avoids VPN/proxy interference on Windows)
_http = requests.Session()
if any(host in API_URL for host in ("127.0.0.1", "localhost")):
    _http.trust_env = False

st.set_page_config(
    page_title="ClauseIQ — Insurance Policy Q&A",
    page_icon="📋",
    layout="wide",
)

# ─── Styles ───────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
        .source-card {
            background: #f0f4ff;
            border-left: 4px solid #4C6EF5;
            padding: 0.6rem 1rem;
            margin-bottom: 0.5rem;
            border-radius: 4px;
            font-size: 0.9rem;
            color: #1a1a1a;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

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


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    st.subheader("📎 Sources")
    for source in sources:
        score_val = source.get("score", 0) or 0
        st.markdown(
            f'<div class="source-card">'
            f"📄 <b>{source['document']}</b> — Page {source['page']} "
            f"({source['doc_type']}) | Score: {score_val:.3f}"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_run_stats(meta: dict) -> None:
    timings = meta.get("timings") or {}
    cols = st.columns(5)
    cols[0].metric("Model", meta.get("model", "—"))
    cols[1].metric("Total", f"{timings.get('total_ms', 0):.0f} ms")
    cols[2].metric("LLM", f"{timings.get('llm_ms', 0):.0f} ms")
    cols[3].metric(
        "Tokens (in/out)",
        f"{meta.get('prompt_tokens', 0) or 0}/{meta.get('completion_tokens', 0) or 0}",
    )
    top = meta.get("top_rerank_score")
    cols[4].metric("Top rerank", f"{top:.2f}" if top is not None else "—")
    st.caption(
        f"embed {timings.get('embed_ms', 0):.1f} ms · "
        f"faiss {timings.get('faiss_ms', 0):.1f} ms · "
        f"rerank {timings.get('rerank_ms', 0):.1f} ms · "
        f"chunks used: {meta.get('num_chunks_used', 0)}"
    )
    if meta.get("is_refusal"):
        st.warning("🛑 The model refused — the answer was not found in the indexed documents.")


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/document.png", width=60)
    st.title("ClauseIQ")
    st.caption("Insurance Policy RAG System")
    st.divider()

    try:
        health = _http.get(f"{API_URL}/health", timeout=30).json()
        st.success("✅ Backend connected")
        col1, col2 = st.columns(2)
        col1.metric("Documents", health.get("num_documents", 0))
        col2.metric("Chunks", health.get("num_chunks", 0))
    except Exception as e:
        st.error(f"❌ Backend not reachable ({type(e).__name__})\nStart: `uvicorn app.api.main:app --reload --reload-dir app`")

    st.divider()

    st.subheader("🔍 Filter Options")
    filter_doc_type = st.selectbox("Document Type", ["All"] + DOC_TYPES)
    filter_document = st.text_input("Specific Document Name (optional)")
    if filter_doc_type == "All":
        filter_doc_type = None
    if not filter_document.strip():
        filter_document = None

    st.divider()

    st.subheader("📤 Upload Documents")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    upload_doc_type = st.selectbox(
        "Document type for upload",
        ["auto"] + DOC_TYPES,
        help="'auto' infers the type from the filename (e.g. policy_*.pdf).",
    )
    if uploaded_file and st.button("Ingest PDF", type="primary"):
        with st.spinner("Ingesting..."):
            resp = _http.post(
                f"{API_URL}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                data={"doc_type": upload_doc_type},
                timeout=300,
            )
        if resp.status_code == 200:
            st.success(f"✅ {uploaded_file.name} ingested!")
            st.json(resp.json()["summary"])
        else:
            st.error(f"Upload failed: {resp.text}")

# ─── Main Area ────────────────────────────────────────────────────────────────

st.title("📋 ClauseIQ — Insurance Policy Q&A")
st.caption("Ask questions about your insurance policies. Answers are grounded in your documents with citations.")

tab_qa, tab_obs = st.tabs(["💬 Policy Q&A", "📊 Observability"])

# ─── Q&A Tab ──────────────────────────────────────────────────────────────────

with tab_qa:
    try:
        docs_resp = _http.get(f"{API_URL}/documents", timeout=10).json()
        if docs_resp.get("total", 0) > 0:
            with st.expander(f"📚 Indexed Documents ({docs_resp['total']})", expanded=False):
                for doc in docs_resp["documents"]:
                    st.markdown(
                        f"**{doc['document']}** — {doc['doc_type']} "
                        f"| {doc['num_pages']} pages | {doc['num_chunks']} chunks"
                    )
        else:
            st.info("No documents indexed yet. Upload PDFs using the sidebar.")
    except Exception:
        pass

    st.subheader("💬 Ask a Question")
    question = st.text_area(
        "Your question:",
        placeholder="e.g. What is the deductible for flood damage? What exclusions apply to home policies?",
        height=80,
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        ask_btn = st.button("Ask", type="primary", use_container_width=True)
    with col2:
        stream_mode = st.toggle("⚡ Stream answer", value=True)

    payload = {
        "question": question,
        "filter_doc_type": filter_doc_type,
        "filter_document": filter_document,
    }

    if ask_btn and question.strip():
        try:
            if stream_mode:
                state = {"sources": [], "done": {}, "error": None}

                def token_gen():
                    with _http.post(
                        f"{API_URL}/ask/stream", json=payload, stream=True, timeout=120
                    ) as resp:
                        if resp.status_code != 200:
                            state["error"] = resp.json().get("detail", resp.text)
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

                st.subheader("📝 Answer")
                with st.spinner("Retrieving and reranking clauses..."):
                    st.write_stream(token_gen())

                if state["error"]:
                    st.error(f"Error: {state['error']}")
                if state["done"]:
                    render_run_stats(state["done"])
                render_sources(state["sources"])
            else:
                with st.spinner("Searching documents and generating answer..."):
                    resp = _http.post(f"{API_URL}/ask", json=payload, timeout=120)
                if resp.status_code == 200:
                    result = resp.json()
                    st.subheader("📝 Answer")
                    st.markdown(result["answer"])
                    render_run_stats(result)
                    render_sources(result["sources"])
                else:
                    st.error(f"Error: {resp.json().get('detail', 'Unknown error')}")

        except requests.exceptions.ConnectionError as e:
            st.error(f"Connection to backend failed ({type(e).__name__}): {e}")
        except Exception as e:
            st.error(f"Unexpected error: {e}")

    elif ask_btn:
        st.warning("Please enter a question.")

# ─── Observability Tab ────────────────────────────────────────────────────────

with tab_obs:
    st.subheader("📊 Query Observability")
    hdr1, hdr2 = st.columns([3, 1])
    with hdr1:
        limit = st.slider("Recent queries to show", 10, 500, 50, step=10)
    with hdr2:
        st.button("🔄 Refresh", use_container_width=True)

    try:
        m_resp = _http.get(f"{API_URL}/metrics", params={"limit": limit}, timeout=10)
        if m_resp.status_code != 200:
            st.error(f"Metrics unavailable: {m_resp.text}")
        else:
            m = m_resp.json()
            if m.get("total_queries", 0) == 0:
                st.info("No queries logged yet. Ask a question in the Q&A tab.")
            else:
                k = st.columns(5)
                k[0].metric("Total queries", m["total_queries"])
                k[1].metric("Avg latency", f"{m['avg_total_ms']:.0f} ms")
                k[2].metric("P95 latency", f"{m['p95_total_ms']:.0f} ms")
                k[3].metric("Refusal rate", f"{m['refusal_rate']:.1%}")
                k[4].metric(
                    "Tokens (in/out)",
                    f"{m['total_prompt_tokens']:,}/{m['total_completion_tokens']:,}",
                )

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Avg latency per stage (ms)**")
                    stage_df = pd.DataFrame(
                        {
                            "stage": ["embed", "faiss", "rerank", "llm"],
                            "ms": [
                                m["avg_embed_ms"], m["avg_faiss_ms"],
                                m["avg_rerank_ms"], m["avg_llm_ms"],
                            ],
                        }
                    ).set_index("stage")
                    st.bar_chart(stage_df)
                with c2:
                    st.markdown("**Model usage**")
                    model_df = pd.DataFrame(
                        list(m["model_breakdown"].items()), columns=["model", "queries"]
                    ).set_index("model")
                    st.bar_chart(model_df)
                    a, r = m.get("avg_top_rerank_answered"), m.get("avg_top_rerank_refused")
                    fmt = lambda v: f"{v:.2f}" if v is not None else "—"  # noqa: E731
                    st.caption(f"Avg top rerank score — answered: {fmt(a)} · refused: {fmt(r)}")

                st.markdown("**Recent queries**")
                recent = pd.DataFrame(m["recent_queries"])
                if not recent.empty:
                    search = st.text_input("Filter questions", "")
                    if search:
                        recent = recent[recent["question"].str.contains(search, case=False, na=False)]
                    cols = [
                        "timestamp", "endpoint", "question", "model_used", "total_ms",
                        "embed_ms", "faiss_ms", "rerank_ms", "llm_ms",
                        "prompt_tokens", "completion_tokens", "top_rerank_score", "is_refusal",
                    ]
                    recent["is_refusal"] = recent["is_refusal"].astype(bool)
                    st.dataframe(recent[[c for c in cols if c in recent.columns]],
                                 use_container_width=True, hide_index=True)
    except requests.exceptions.ConnectionError as e:
        st.error(f"Cannot reach the backend ({type(e).__name__}): {e}")
