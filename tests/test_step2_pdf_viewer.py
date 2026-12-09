"""
Step 2 tests — visual citation highlighting.
Offline: fake embedder/reranker/LLM, PDFs generated with PyMuPDF in tmp dirs.
"""

from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

import app.api.main as api
from app.visualization.pdf_highlighter import (
    InvalidDocumentName,
    PageOutOfRange,
    extract_best_snippet,
    render_highlighted_page,
    resolve_pdf_path,
)
from tests.conftest import make_pdf

ROOT = Path(__file__).resolve().parents[1]
PNG_SIG = b"\x89PNG\r\n\x1a\n"

FLOOD_CHUNK = (
    "DOCUMENT TYPE: POLICY ENDORSEMENT\n"
    "POLICY IDENTIFIER: endorsement_flood_addon_001\n"
    "SECTION 1: ENDORSEMENT DETAILS\n"
    "This endorsement modifies the underlying Homeowners Policy to include coverage for direct\n"
    "physical loss by or from a Flood.\n"
    "•\n"
    "Maximum claim payout for flood damage: $50,000 per incident.\n"
    "SECTION 2: DEDUCTIBLES\n"
    "A separate and distinct $5,000 annual deductible applies specifically to flood damage claims.\n"
    "SECTION 3: WAITING PERIOD\n"
    "Coverage under this endorsement does not take effect until a strict 30-day waiting period has\n"
    "elapsed from the date of purchase.\n"
)


# ─── Snippet extraction ───────────────────────────────────────────────────────

def test_snippet_skips_headers_and_picks_relevant_clause():
    s = extract_best_snippet(FLOOD_CHUNK, "What is the deductible for flood damage?")
    assert "$5,000 annual deductible" in s
    assert "DOCUMENT TYPE" not in s


def test_snippet_joins_wrapped_lines():
    s = extract_best_snippet(FLOOD_CHUNK, "How long is the waiting period?")
    assert s.startswith("Coverage under this endorsement")
    assert "elapsed from the date of purchase." in s  # wrapped continuation joined


def test_snippet_ignores_document_identity_terms():
    chunk = (
        "SECTION 1: COVERAGE SUMMARY\n"
        "This Premium Homeowners Policy provides extensive, comprehensive coverage for\n"
        "high-value primary residences.\n"
        "•\nMaximum claim payout (Dwelling limit): $750,000 per incident.\n"
    )
    q = "What is the dwelling coverage limit for the premium homeowners policy?"
    s = extract_best_snippet(chunk, q, document="policy_home_premium_002")
    assert "$750,000" in s


def test_snippet_fallback_and_truncation():
    assert extract_best_snippet(FLOOD_CHUNK, "").startswith("This endorsement modifies")
    long_chunk = "Body text " + "word " * 200 + "end."
    s = extract_best_snippet(long_chunk, "word", max_chars=80)
    assert len(s) <= 81 and s.endswith("…")
    assert extract_best_snippet("", "anything") == ""


# ─── PDF resolution ───────────────────────────────────────────────────────────

def test_resolve_prefers_first_dir(tmp_path):
    up, raw = tmp_path / "up", tmp_path / "raw"
    up.mkdir()
    raw.mkdir()
    make_pdf(raw / "doc_a.pdf", ["raw version of the document text here"])
    assert resolve_pdf_path("doc_a", [up, raw]) == (raw / "doc_a.pdf").resolve()
    make_pdf(up / "doc_a.pdf", ["uploaded version of the document text"])
    assert resolve_pdf_path("doc_a", [up, raw]) == (up / "doc_a.pdf").resolve()
    assert resolve_pdf_path("doc_a.pdf", [up, raw]) == (up / "doc_a.pdf").resolve()
    assert resolve_pdf_path("missing", [up, raw]) is None


@pytest.mark.parametrize("bad", ["../secret", "..", "a/b", "a\\b", "", ".hidden", "x..y", "a b"])
def test_resolve_rejects_unsafe_names(tmp_path, bad):
    with pytest.raises(InvalidDocumentName):
        resolve_pdf_path(bad, [tmp_path])


# ─── Rendering ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "policy_test_001.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "SECTION 2: DEDUCTIBLES", fontsize=11)
    p1.insert_text((72, 90), "A separate $5,000 annual deductible applies to flood claims.", fontsize=11)
    p1.insert_text((72, 108), "This deductible cannot be combined with other deductibles.", fontsize=11)
    doc.new_page().insert_text((72, 72), "Page two content about exclusions.", fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def test_render_with_exact_highlight(sample_pdf):
    plain, n0, total = render_highlighted_page(sample_pdf, 1, None, dpi=72)
    hl, n1, _ = render_highlighted_page(
        sample_pdf, 1, "A separate $5,000 annual deductible applies to flood claims.", dpi=72
    )
    assert plain.startswith(PNG_SIG) and hl.startswith(PNG_SIG)
    assert total == 2 and n0 == 0 and n1 >= 1
    assert plain != hl  # highlight changes pixels


def test_render_multiline_highlight(sample_pdf):
    text = ("A separate $5,000 annual deductible applies to flood claims. "
            "This deductible cannot be combined with other deductibles.")
    _, n, _ = render_highlighted_page(sample_pdf, 1, text, dpi=72)
    assert n >= 2  # spans both lines


def test_render_fallback_word_windows(sample_pdf):
    # Not present verbatim (extra words), but 6-word windows still match
    text = "Note: A separate $5,000 annual deductible applies to flood claims, always and forever."
    _, n, _ = render_highlighted_page(sample_pdf, 1, text, dpi=72)
    assert n >= 1


def test_render_no_match_and_does_not_modify_pdf(sample_pdf):
    before = sample_pdf.read_bytes()
    _, n, _ = render_highlighted_page(sample_pdf, 1, "completely unrelated alien spacecraft text", dpi=72)
    assert n == 0
    assert sample_pdf.read_bytes() == before


def test_render_page_out_of_range(sample_pdf):
    with pytest.raises(PageOutOfRange):
        render_highlighted_page(sample_pdf, 3)
    with pytest.raises(PageOutOfRange):
        render_highlighted_page(sample_pdf, 0)


# ─── Pipeline / API ───────────────────────────────────────────────────────────

def test_ask_sources_include_snippet(pipeline):
    out = pipeline.ask("What is the flood damage deductible?")
    assert all("snippet" in s and s["snippet"] for s in out["sources"])
    assert "$2,500" in out["sources"][0]["snippet"]
    events = list(pipeline.ask_stream("flood damage deductible"))
    assert all("snippet" in s for s in events[0]["sources"])


@pytest.fixture
def client(pipeline, tmp_path, monkeypatch):
    up, raw = tmp_path / "uploaded_pdfs", tmp_path / "raw_pdfs"
    up.mkdir()
    raw.mkdir()
    make_pdf(raw / "policy_home_standard_001.pdf",
             ["Flood damage deductible is $2,500 under the home standard policy.",
              "Second page of the standard policy."])
    monkeypatch.setattr(api, "_pipeline", pipeline)
    monkeypatch.setattr(api, "FAISS_INDEX_PATH", str(tmp_path / "idx" / "faiss_index"))
    monkeypatch.setattr(api, "UPLOAD_PDF_DIR", up)
    monkeypatch.setattr(api, "RAW_PDF_DIR", raw)
    monkeypatch.setattr(api, "pdf_search_dirs", lambda: [up, raw])
    return TestClient(api.app)


def test_page_endpoint_returns_highlighted_png(client):
    r = client.get(
        "/documents/policy_home_standard_001/page/1",
        params={"highlight": "Flood damage deductible is $2,500", "dpi": 72},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(PNG_SIG)
    assert int(r.headers["X-Highlight-Matches"]) >= 1
    assert r.headers["X-Page-Count"] == "2"


def test_page_endpoint_without_highlight(client):
    r = client.get("/documents/policy_home_standard_001/page/2", params={"dpi": 72})
    assert r.status_code == 200 and r.headers["X-Highlight-Matches"] == "0"


def test_page_endpoint_errors(client):
    assert client.get("/documents/policy_home_standard_001/page/3").status_code == 404
    assert client.get("/documents/policy_home_standard_001/page/0").status_code == 400
    assert client.get("/documents/not_a_doc/page/1").status_code == 404
    assert client.get("/documents/..%2Fsecret/page/1").status_code in (400, 404)
    assert client.get("/documents/bad..name/page/1").status_code == 400
    assert client.get("/documents/policy_home_standard_001/page/1",
                      params={"dpi": 999}).status_code == 422


def test_documents_lists_pdf_availability(client):
    docs = {d["document"]: d for d in client.get("/documents").json()["documents"]}
    assert docs["policy_home_standard_001"]["pdf_available"] is True
    assert docs["exclusion_general_001"]["pdf_available"] is False


def test_ask_endpoint_snippet_round_trips_to_viewer(client):
    src = client.post("/ask", json={"question": "flood damage deductible?"}).json()["sources"][0]
    r = client.get(f"/documents/{src['document']}/page/{src['page']}",
                   params={"highlight": src["snippet"], "dpi": 72})
    assert r.status_code == 200 and int(r.headers["X-Highlight-Matches"]) >= 1


# ─── Real corpus smoke test (local files only, skipped if absent) ─────────────

REAL_PDF = ROOT / "raw_pdfs_v2" / "endorsement_flood_addon_001.pdf"


@pytest.mark.skipif(not REAL_PDF.exists(), reason="sample corpus not present")
def test_real_pdf_flood_deductible_highlight():
    snippet = extract_best_snippet(FLOOD_CHUNK, "What is the deductible for flood damage?",
                                   document="endorsement_flood_addon_001")
    png, n, total = render_highlighted_page(REAL_PDF, 1, snippet, dpi=72)
    assert png.startswith(PNG_SIG)
    assert n >= 1 and total == 4
