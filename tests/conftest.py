"""
Shared pytest fixtures for ClauseIQ.

Everything here is offline: a hashing embedder, a word-overlap reranker
and a fake Gemini LLM. No models are downloaded and no Gemini quota is used.
"""

import hashlib
import re
import sys
from pathlib import Path

import fitz
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline import RAGPipeline  # noqa: E402

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (384-dim, L2-normalized)."""

    dimension = 384

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimension, dtype=np.float32)
        for w in _words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dimension] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts, batch_size=64):
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query):
        return self._vec(query).reshape(1, -1).astype(np.float32)


class FakeReranker:
    """Scores by word overlap, mimicking cross-encoder logits (can be negative)."""

    def rerank(self, query, chunks, top_k=5):
        q = set(_words(query))
        out = [
            {**c, "rerank_score": float(len(q & set(_words(c["text"]))) - 3)}
            for c in chunks
        ]
        out.sort(key=lambda c: c["rerank_score"], reverse=True)
        return out[:top_k]


class FakeLLM:
    """Stand-in for GeminiLLM with generate / generate_stream / generate_structured."""

    def __init__(self, answer="The flood deductible is $2,500 (policy_home_standard_001, Page 1).",
                 model="gemini-flash-latest", used_model=None, structured_response=None):
        self.model = model
        self.used_model = used_model or model
        self.answer = answer
        self.structured_response = structured_response
        self.calls = 0
        self.last_prompt = None

    def generate(self, question, chunks, temperature=0.1, max_tokens=2048):
        self.calls += 1
        return {"answer": self.answer, "model": self.used_model,
                "prompt_tokens": 120, "completion_tokens": 18}

    def generate_stream(self, question, chunks, temperature=0.1, max_tokens=2048):
        self.calls += 1
        words = self.answer.split(" ")
        for i, w in enumerate(words):
            yield {"type": "token", "text": w + (" " if i < len(words) - 1 else "")}
        yield {"type": "done", "answer": self.answer, "model": self.used_model,
               "prompt_tokens": 120, "completion_tokens": 18}

    def generate_structured(self, prompt, response_schema, temperature=0.1, max_tokens=4096):
        self.calls += 1
        self.last_prompt = prompt
        obj = self.structured_response
        if callable(obj):
            obj = obj(prompt, response_schema)
        if not isinstance(obj, response_schema):
            obj = response_schema.model_validate(obj)
        return {
            "parsed": obj,
            "raw_text": obj.model_dump_json(),
            "model": self.used_model,
            "prompt_tokens": 410,
            "completion_tokens": 165,
        }


SAMPLE_CHUNKS = [
    {"text": "Flood damage deductible is $2,500 under the home standard policy.",
     "document": "policy_home_standard_001", "page": 1, "doc_type": "policy",
     "chunk_id": "policy_home_standard_001_p1_c0", "tokens": 14},
    {"text": "War, nuclear hazard and intentional acts are excluded from coverage.",
     "document": "exclusion_general_001", "page": 2, "doc_type": "exclusion",
     "chunk_id": "exclusion_general_001_p2_c0", "tokens": 13},
    {"text": "Claims must be filed within 30 days with photos and a repair estimate.",
     "document": "claim_process_guidelines_001", "page": 1, "doc_type": "claim",
     "chunk_id": "claim_process_guidelines_001_p1_c0", "tokens": 15},
]


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def pipeline(tmp_path, fake_llm):
    p = RAGPipeline(
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm=fake_llm,
        telemetry_db_path=tmp_path / "telemetry.db",
    )
    p.vector_store.add_chunks(
        [dict(c) for c in SAMPLE_CHUNKS],
        p.embedder.embed([c["text"] for c in SAMPLE_CHUNKS]),
    )
    return p
