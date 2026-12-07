"""Unit tests for the SQLite telemetry store."""

import sqlite3

from app.evaluation.metrics import compute_refusal_rate
from app.observability.telemetry import TelemetryLogger, _percentile, is_refusal_answer


def test_schema_created(tmp_path):
    db = tmp_path / "t.db"
    TelemetryLogger(db)
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(query_logs)")}
    for c in ["embed_ms", "faiss_ms", "rerank_ms", "llm_ms", "total_ms", "model_used",
              "prompt_tokens", "completion_tokens", "top_rerank_score", "is_refusal"]:
        assert c in cols


def test_empty_summary(tmp_path):
    m = TelemetryLogger(tmp_path / "t.db").get_summary_metrics()
    assert m["total_queries"] == 0
    assert m["recent_queries"] == []
    assert m["model_breakdown"] == {}


def test_is_refusal_answer():
    assert is_refusal_answer("I cannot find this information in the provided documents.")
    assert not is_refusal_answer("The deductible is $500.")
    assert not is_refusal_answer(None)


def test_metrics_refusal_rate_uses_shared_helper():
    results = [
        {"is_answerable": False, "answer": "I cannot find this information."},
        {"is_answerable": False, "answer": "It is $5."},
        {"is_answerable": True, "answer": "x"},
    ]
    out = compute_refusal_rate(results)
    assert out["num_refused"] == 1 and out["refusal_rate"] == 0.5


def test_percentile():
    assert _percentile([], 95) == 0.0
    assert _percentile([5.0], 95) == 5.0
    assert _percentile(list(map(float, range(1, 101))), 95) == 95.0


def test_log_and_aggregate(tmp_path):
    t = TelemetryLogger(tmp_path / "t.db")
    t.log_query(endpoint="/ask", question="q1", embed_ms=10, faiss_ms=1, rerank_ms=40,
                llm_ms=900, total_ms=1000, model_used="gemini-flash-latest",
                prompt_tokens=100, completion_tokens=20, num_chunks_used=5,
                top_rerank_score=6.5, is_refusal=False)
    t.log_query(endpoint="/ask/stream", question="q2", embed_ms=20, faiss_ms=3, rerank_ms=60,
                llm_ms=1900, total_ms=2000, model_used="gemini-flash-lite-latest",
                prompt_tokens=50, completion_tokens=10, num_chunks_used=5,
                top_rerank_score=-4.0, is_refusal=True)

    m = t.get_summary_metrics(limit=1)
    assert m["total_queries"] == 2
    assert m["refusal_count"] == 1 and m["refusal_rate"] == 0.5
    assert m["avg_total_ms"] == 1500.0
    assert m["p95_total_ms"] == 2000.0
    assert m["avg_embed_ms"] == 15.0
    assert m["total_prompt_tokens"] == 150
    assert m["model_breakdown"] == {"gemini-flash-latest": 1, "gemini-flash-lite-latest": 1}
    assert m["endpoint_breakdown"] == {"/ask": 1, "/ask/stream": 1}
    assert m["avg_top_rerank_answered"] == 6.5
    assert m["avg_top_rerank_refused"] == -4.0
    assert len(m["recent_queries"]) == 1
    assert m["recent_queries"][0]["question"] == "q2"  # most recent first
