"""
Pipeline + API tests for Step 1 (bug fixes, streaming, observability).
Uses injected fake embedder / reranker / LLM — zero Gemini calls.
"""

import json

import pytest
from fastapi.testclient import TestClient

import app.api.main as api
from app.pipeline import NO_CONTEXT_ANSWER
from tests.conftest import FakeLLM, make_pdf


# ─── Pipeline ─────────────────────────────────────────────────────────────────

def test_ask_returns_legacy_and_observability_fields(pipeline):
    out = pipeline.ask("What is the flood damage deductible?")
    for key in ["question", "answer", "sources", "model", "num_chunks_used"]:
        assert key in out
    assert out["sources"][0]["document"] == "policy_home_standard_001"
    assert set(out["timings"]) == {"embed_ms", "faiss_ms", "rerank_ms", "llm_ms", "total_ms"}
    assert out["timings"]["total_ms"] >= out["timings"]["llm_ms"]
    assert out["prompt_tokens"] == 120 and out["completion_tokens"] == 18
    assert out["top_rerank_score"] == out["sources"][0]["score"]
    assert out["is_refusal"] is False

    m = pipeline.telemetry.get_summary_metrics()
    assert m["total_queries"] == 1
    assert m["recent_queries"][0]["endpoint"] == "/ask"


def test_ask_logs_fallback_model(pipeline):
    pipeline.llm = FakeLLM(used_model="gemini-flash-lite-latest")
    out = pipeline.ask("flood deductible?")
    assert out["model"] == "gemini-flash-lite-latest"
    assert pipeline.telemetry.get_summary_metrics()["model_breakdown"] == {
        "gemini-flash-lite-latest": 1
    }


def test_ask_refusal_flag(pipeline):
    pipeline.llm = FakeLLM(answer="I cannot find this information in the provided documents.")
    out = pipeline.ask("Does the policy cover alien abduction?")
    assert out["is_refusal"] is True
    assert pipeline.telemetry.get_summary_metrics()["refusal_count"] == 1


def test_ask_no_chunks_skips_llm(pipeline, fake_llm):
    out = pipeline.ask("anything", filter_document="does_not_exist")
    assert out["answer"] == NO_CONTEXT_ANSWER
    assert out["num_chunks_used"] == 0
    assert fake_llm.calls == 0


def test_ask_stream_event_sequence(pipeline):
    events = list(pipeline.ask_stream("flood damage deductible"))
    types = [e["type"] for e in events]
    assert types[0] == "sources" and types[-1] == "done"
    assert "token" in types
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert streamed == events[-1]["answer"]
    assert events[-1]["timings"]["llm_ms"] >= 0
    assert pipeline.telemetry.get_summary_metrics()["endpoint_breakdown"] == {"/ask/stream": 1}


def test_retrieve_unchanged_for_eval(pipeline):
    chunks = pipeline.retrieve("flood damage deductible")
    assert isinstance(chunks, list) and chunks[0]["document"] == "policy_home_standard_001"


def test_telemetry_failure_does_not_break_ask(pipeline):
    class Boom:
        def log_query(self, **_):
            raise RuntimeError("disk full")
    pipeline.telemetry = Boom()
    assert pipeline.ask("flood deductible?")["answer"]


def test_ingest_file_doc_type_override_and_replace(pipeline, tmp_path):
    pdf = make_pdf(tmp_path / "acme_rider.pdf",
                   ["Acme rider: earthquake damage covered up to $50,000 after a 30 day waiting period."])
    s1 = pipeline.ingest_file(pdf, doc_type="endorsement")
    assert s1["doc_type"] == "endorsement" and s1["num_chunks"] == 1
    assert s1["replaced_chunks"] == 0
    before = pipeline.num_chunks

    s2 = pipeline.ingest_file(pdf, doc_type="endorsement")  # re-upload
    assert s2["replaced_chunks"] == 1
    assert pipeline.num_chunks == before  # no duplicates
    hits = pipeline.retrieve("earthquake waiting period", filter_doc_type="endorsement")
    assert hits and hits[0]["document"] == "acme_rider"


# ─── API ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def client(pipeline, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_pipeline", pipeline)
    monkeypatch.setattr(api, "FAISS_INDEX_PATH", str(tmp_path / "idx" / "faiss_index"))
    monkeypatch.setattr(api, "UPLOAD_PDF_DIR", tmp_path / "uploaded_pdfs")
    return TestClient(api.app)


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        etype = next(l[6:].strip() for l in lines if l.startswith("event:"))
        data = json.loads("".join(l[5:].strip() for l in lines if l.startswith("data:")))
        events.append((etype, data))
    return events


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["num_chunks"] == 3


def test_ask_endpoint_backwards_compatible(client):
    r = client.post("/ask", json={"question": "flood damage deductible?"})
    assert r.status_code == 200
    body = r.json()
    for key in ["question", "answer", "sources", "model", "num_chunks_used",
                "timings", "prompt_tokens", "completion_tokens", "top_rerank_score", "is_refusal"]:
        assert key in body


def test_ask_empty_question(client):
    assert client.post("/ask", json={"question": "  "}).status_code == 400


def test_ask_without_llm_returns_503(client, pipeline):
    pipeline.llm = None
    r = client.post("/ask", json={"question": "flood deductible?"})
    assert r.status_code == 503


def test_ask_stream_sse(client):
    r = client.post("/ask/stream", json={"question": "flood damage deductible?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    assert events[0][0] == "sources" and events[-1][0] == "done"
    tokens = "".join(d["text"] for e, d in events if e == "token")
    assert tokens == events[-1][1]["answer"]
    assert events[-1][1]["model"] == "gemini-flash-latest"


def test_ask_stream_error_event(client, pipeline):
    class Broken(FakeLLM):
        def generate_stream(self, *a, **k):
            raise RuntimeError("429 RESOURCE_EXHAUSTED on both models")
            yield  # pragma: no cover
    pipeline.llm = Broken()
    events = _parse_sse(client.post("/ask/stream", json={"question": "flood?"}).text)
    assert events[-1][0] == "error" and "429" in events[-1][1]["detail"]


def test_metrics_endpoint(client):
    client.post("/ask", json={"question": "flood damage deductible?"})
    client.post("/ask/stream", json={"question": "claim filing deadline?"})
    m = client.get("/metrics", params={"limit": 10}).json()
    assert m["total_queries"] == 2
    assert m["endpoint_breakdown"] == {"/ask": 1, "/ask/stream": 1}
    assert len(m["recent_queries"]) == 2
    assert client.get("/metrics", params={"limit": 0}).status_code == 422


def test_upload_persists_pdf_and_honors_doc_type(client, tmp_path):
    pdf = make_pdf(tmp_path / "src.pdf",
                   ["Rider: hail damage covered with a $1,000 deductible for roofs."])
    r = client.post(
        "/upload",
        files={"file": ("my rider (v2).pdf", pdf.read_bytes(), "application/pdf")},
        data={"doc_type": "endorsement"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    saved = tmp_path / "uploaded_pdfs" / "my_rider_v2.pdf"
    assert saved.exists()  # persisted, not a temp dir
    assert body["summary"]["doc_type"] == "endorsement"
    assert (tmp_path / "idx" / "faiss_index.faiss").exists()

    docs = {d["document"]: d for d in client.get("/documents").json()["documents"]}
    assert docs["my_rider_v2"]["doc_type"] == "endorsement"


def test_upload_rejects_bad_input(client):
    r = client.post("/upload", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    r = client.post("/upload", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400
    r = client.post("/upload", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")},
                    data={"doc_type": "bogus"})
    assert r.status_code == 400
