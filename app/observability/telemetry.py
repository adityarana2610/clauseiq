"""
ClauseIQ — Query Telemetry (SQLite)

Logs one row per answered query with per-stage latencies, model used,
token counts, top rerank score and refusal flag. Uses only the Python
built-in sqlite3 module — zero external services.
"""

from __future__ import annotations

from contextlib import closing
import math
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

# Kept in sync with app.evaluation.metrics.compute_refusal_rate
REFUSAL_PHRASES = [
    "cannot find",
    "not in the",
    "not mentioned",
    "no information",
    "don't have",
    "do not have",
    "unable to find",
]


def is_refusal_answer(answer: str | None) -> bool:
    """Heuristic refusal detector shared by telemetry and evaluation."""
    text = (answer or "").lower()
    return any(phrase in text for phrase in REFUSAL_PHRASES)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS query_logs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT    NOT NULL,
    endpoint          TEXT    NOT NULL,
    question          TEXT    NOT NULL,
    filter_doc_type   TEXT,
    filter_document   TEXT,
    embed_ms          REAL    NOT NULL DEFAULT 0,
    faiss_ms          REAL    NOT NULL DEFAULT 0,
    rerank_ms         REAL    NOT NULL DEFAULT 0,
    llm_ms            REAL    NOT NULL DEFAULT 0,
    total_ms          REAL    NOT NULL DEFAULT 0,
    model_used        TEXT,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    num_chunks_used   INTEGER NOT NULL DEFAULT 0,
    top_rerank_score  REAL,
    is_refusal        INTEGER NOT NULL DEFAULT 0,
    error             TEXT
);
CREATE INDEX IF NOT EXISTS idx_query_logs_ts ON query_logs(timestamp);
"""

_COLUMNS = [
    "endpoint", "question", "filter_doc_type", "filter_document",
    "embed_ms", "faiss_ms", "rerank_ms", "llm_ms", "total_ms",
    "model_used", "prompt_tokens", "completion_tokens", "num_chunks_used",
    "top_rerank_score", "is_refusal", "error",
]


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (no numpy dependency)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered), max(1, math.ceil(pct / 100.0 * len(ordered))))
    return float(ordered[rank - 1])


class TelemetryLogger:
    """Thread-safe SQLite logger for RAG query telemetry."""

    def __init__(self, db_path: str | Path = "data/telemetry.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ─── Write ────────────────────────────────────────────────────────────────

    def log_query(self, **fields) -> int:
        """Insert one query record. Unknown keys are ignored. Returns row id."""
        row = {col: fields.get(col) for col in _COLUMNS}
        row["endpoint"] = row["endpoint"] or "/ask"
        row["question"] = row["question"] or ""
        for col in ("embed_ms", "faiss_ms", "rerank_ms", "llm_ms", "total_ms"):
            row[col] = round(float(row[col] or 0.0), 3)
        for col in ("prompt_tokens", "completion_tokens", "num_chunks_used"):
            row[col] = int(row[col] or 0)
        row["is_refusal"] = 1 if row["is_refusal"] else 0
        if row["top_rerank_score"] is not None:
            row["top_rerank_score"] = float(row["top_rerank_score"])

        timestamp = fields.get("timestamp") or datetime.now(timezone.utc).isoformat()
        cols = ["timestamp"] + _COLUMNS
        placeholders = ", ".join("?" for _ in cols)
        values = [timestamp] + [row[c] for c in _COLUMNS]

        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    f"INSERT INTO query_logs ({', '.join(cols)}) VALUES ({placeholders})",
                    values,
                )
                return int(cur.lastrowid)

    # ─── Read ─────────────────────────────────────────────────────────────────

    def get_summary_metrics(self, limit: int = 50) -> dict:
        """Aggregate dashboard metrics plus the most recent `limit` queries."""
        limit = max(1, min(int(limit), 1000))
        with closing(self._connect()) as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT * FROM query_logs ORDER BY id ASC"
            ).fetchall()]

        total = len(rows)
        if total == 0:
            return {
                "total_queries": 0,
                "refusal_count": 0,
                "refusal_rate": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "avg_total_ms": 0.0,
                "p95_total_ms": 0.0,
                "avg_embed_ms": 0.0,
                "avg_faiss_ms": 0.0,
                "avg_rerank_ms": 0.0,
                "avg_llm_ms": 0.0,
                "model_breakdown": {},
                "endpoint_breakdown": {},
                "avg_top_rerank_answered": None,
                "avg_top_rerank_refused": None,
                "recent_queries": [],
            }

        def avg(key: str) -> float:
            return round(sum(r[key] or 0.0 for r in rows) / total, 2)

        def avg_or_none(vals: list[float]) -> float | None:
            return round(sum(vals) / len(vals), 4) if vals else None

        refusals = sum(r["is_refusal"] for r in rows)
        model_breakdown: dict[str, int] = {}
        endpoint_breakdown: dict[str, int] = {}
        for r in rows:
            m = r["model_used"] or "unknown"
            model_breakdown[m] = model_breakdown.get(m, 0) + 1
            endpoint_breakdown[r["endpoint"]] = endpoint_breakdown.get(r["endpoint"], 0) + 1

        answered_scores = [
            r["top_rerank_score"] for r in rows
            if not r["is_refusal"] and r["top_rerank_score"] is not None
        ]
        refused_scores = [
            r["top_rerank_score"] for r in rows
            if r["is_refusal"] and r["top_rerank_score"] is not None
        ]

        return {
            "total_queries": total,
            "refusal_count": refusals,
            "refusal_rate": round(refusals / total, 4),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
            "avg_total_ms": avg("total_ms"),
            "p95_total_ms": round(_percentile([r["total_ms"] for r in rows], 95), 2),
            "avg_embed_ms": avg("embed_ms"),
            "avg_faiss_ms": avg("faiss_ms"),
            "avg_rerank_ms": avg("rerank_ms"),
            "avg_llm_ms": avg("llm_ms"),
            "model_breakdown": model_breakdown,
            "endpoint_breakdown": endpoint_breakdown,
            "avg_top_rerank_answered": avg_or_none(answered_scores),
            "avg_top_rerank_refused": avg_or_none(refused_scores),
            "recent_queries": list(reversed(rows[-limit:])),
        }
