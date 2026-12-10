"""
Step 3 tests — Structured JSON output + Side-by-Side Policy & Endorsement Diff Matrix.
100% offline: Gemini client and embeddings are mocked (zero API quota used).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import app.api.main as api
from app.generation.llm import FALLBACK_MODEL, PRIMARY_MODEL, GeminiLLM
from app.generation.prompt import build_compare_prompt
from app.generation.schemas import ComparisonRow, PolicyComparisonOutput
from tests.conftest import FakeLLM


def _sample_comparison_output(
    *,
    has_override_flag: bool = True,
    has_conflict_flag: bool = False,
) -> PolicyComparisonOutput:
    return PolicyComparisonOutput(
        executive_summary=(
            "The Flood Endorsement adds $50,000 flood coverage but overrides the standard "
            "policy's $2,500 flood deductible with a separate $5,000 annual deductible and a 30-day waiting period."
        ),
        relationship="policy_and_endorsement",
        has_endorsement_override=has_override_flag,
        has_conflict=has_conflict_flag,
        override_or_conflict_alerts=[
            "Flood Endorsement ($5,000 deductible, p.1) supersedes Standard Home Policy ($2,500 flood deductible, p.1)."
        ],
        rows=[
            ComparisonRow(
                category="Deductibles",
                dimension="Flood Damage Deductible",
                status="endorsement_override",
                doc_a_value="$2,500 annual deductible (if endorsed)",
                doc_a_page=1,
                doc_a_quote="a $2,500 annual deductible for flood damage (if endorsed)",
                doc_b_value="Separate $5,000 annual deductible",
                doc_b_page=1,
                doc_b_quote="A separate and distinct $5,000 annual deductible applies specifically to flood damage claims.",
                impact_note="The endorsement's separate $5,000 flood deductible supersedes the base policy.",
            ),
            ComparisonRow(
                category="Waiting Period",
                dimension="Coverage Effective Waiting Period",
                status="only_in_b",
                doc_a_value="Not specified",
                doc_a_page=None,
                doc_a_quote="",
                doc_b_value="Strict 30-day waiting period from purchase",
                doc_b_page=1,
                doc_b_quote="strict 30-day waiting period has elapsed from the date of purchase",
                impact_note="Flood claims during the first 30 days after adding the rider are not covered.",
            ),
            ComparisonRow(
                category="Exclusions",
                dimension="War & Nuclear Hazard",
                status="match",
                doc_a_value="Excluded",
                doc_a_page=2,
                doc_a_quote="War, nuclear hazard and intentional acts are excluded",
                doc_b_value="Excluded",
                doc_b_page=2,
                doc_b_quote="War and nuclear hazards are excluded",
                impact_note="Both documents exclude war and nuclear losses.",
            ),
        ],
    )


# ─── GeminiLLM.generate_structured ────────────────────────────────────────────

@pytest.fixture
def mocked_llm():
    with patch("app.generation.llm.genai.Client") as client_cls:
        client_cls.return_value = MagicMock()
        yield GeminiLLM(api_key="test-key")


def _struct_resp(model_obj: PolicyComparisonOutput | None = None, text: str = "", p: int = 300, c: int = 120):
    usage = SimpleNamespace(prompt_token_count=p, candidates_token_count=c)
    return SimpleNamespace(parsed=model_obj, text=text, usage_metadata=usage)


def test_generate_structured_passes_json_schema_and_uses_parsed(mocked_llm):
    sample = _sample_comparison_output()
    mocked_llm._client.models.generate_content.return_value = _struct_resp(
        model_obj=sample, text=sample.model_dump_json(), p=512, c=204
    )
    out = mocked_llm.generate_structured("compare prompt", PolicyComparisonOutput)
    assert isinstance(out["parsed"], PolicyComparisonOutput)
    assert out["model"] == PRIMARY_MODEL
    assert (out["prompt_tokens"], out["completion_tokens"]) == (512, 204)

    call_kwargs = mocked_llm._client.models.generate_content.call_args.kwargs
    cfg = call_kwargs["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is PolicyComparisonOutput


def test_generate_structured_parses_json_text_with_fences(mocked_llm):
    sample = _sample_comparison_output()
    fenced = f"```json\n{sample.model_dump_json()}\n```"
    mocked_llm._client.models.generate_content.return_value = _struct_resp(
        model_obj=None, text=fenced
    )
    out = mocked_llm.generate_structured("compare prompt", PolicyComparisonOutput)
    assert out["parsed"].relationship == "policy_and_endorsement"
    assert len(out["parsed"].rows) == 3


def test_generate_structured_fallback_on_429(mocked_llm):
    sample = _sample_comparison_output()
    mocked_llm._client.models.generate_content.side_effect = [
        Exception("429 RESOURCE_EXHAUSTED"),
        _struct_resp(model_obj=sample),
    ]
    out = mocked_llm.generate_structured("compare prompt", PolicyComparisonOutput)
    assert out["model"] == FALLBACK_MODEL
    second_call = mocked_llm._client.models.generate_content.call_args_list[1]
    assert second_call.kwargs["model"] == FALLBACK_MODEL


def test_generate_structured_fallback_on_504_and_truncated_json(mocked_llm):
    sample = _sample_comparison_output()
    # 504 DEADLINE_EXCEEDED falls back cleanly
    mocked_llm._client.models.generate_content.side_effect = [
        Exception("504 DEADLINE_EXCEEDED"),
        _struct_resp(model_obj=sample),
    ]
    out = mocked_llm.generate_structured("compare prompt", PolicyComparisonOutput)
    assert out["model"] == FALLBACK_MODEL

    # Truncated JSON from primary falls back cleanly
    mocked_llm._primary_cooldown_until = 0.0
    mocked_llm._client.models.generate_content.side_effect = [
        _struct_resp(model_obj=None, text='{"executive_summary": "trunc'),
        _struct_resp(model_obj=sample),
    ]
    out2 = mocked_llm.generate_structured("compare prompt", PolicyComparisonOutput)
    assert out2["model"] == FALLBACK_MODEL
    assert len(out2["parsed"].rows) == 3


# ─── VectorStore.get_document_chunks & Prompt ─────────────────────────────────

def test_get_document_chunks_sorted_by_page(pipeline):
    # Add out-of-order pages for a document
    extra = [
        {"text": "Page 3 text about cancellations.", "document": "policy_multi",
         "page": 3, "doc_type": "policy", "chunk_id": "policy_multi_p3_c0", "tokens": 6},
        {"text": "Page 1 text about limits.", "document": "policy_multi",
         "page": 1, "doc_type": "policy", "chunk_id": "policy_multi_p1_c0", "tokens": 6},
        {"text": "Page 2 text about deductibles.", "document": "policy_multi",
         "page": 2, "doc_type": "policy", "chunk_id": "policy_multi_p2_c0", "tokens": 6},
    ]
    pipeline.vector_store.add_chunks(extra, pipeline.embedder.embed([c["text"] for c in extra]))
    ordered = pipeline.vector_store.get_document_chunks("policy_multi")
    assert [c["page"] for c in ordered] == [1, 2, 3]
    assert pipeline.vector_store.get_document_chunks("does_not_exist") == []


def test_build_compare_prompt_includes_docs_and_focus():
    prompt = build_compare_prompt(
        doc_a="doc_a", doc_a_type="policy",
        chunks_a=[{"page": 1, "text": "Deductible $1,000"}],
        doc_b="doc_b", doc_b_type="endorsement",
        chunks_b=[{"page": 1, "text": "Deductible $5,000"}],
        focus="deductibles",
    )
    assert "DOCUMENT A: doc_a (type: policy)" in prompt
    assert "DOCUMENT B: doc_b (type: endorsement)" in prompt
    assert "FOCUS PRIORITY" in prompt and "deductibles" in prompt


# ─── Pipeline.compare_documents & POST /compare ───────────────────────────────

@pytest.fixture
def compare_pipeline(pipeline):
    # Add an endorsement doc alongside SAMPLE_CHUNKS
    endorse = [
        {"text": "A separate and distinct $5,000 annual deductible applies specifically to flood damage claims.",
         "document": "endorsement_flood_addon_001", "page": 1, "doc_type": "endorsement",
         "chunk_id": "endorsement_flood_addon_001_p1_c0", "tokens": 16},
    ]
    pipeline.vector_store.add_chunks(endorse, pipeline.embedder.embed([endorse[0]["text"]]))
    pipeline.llm = FakeLLM(structured_response=_sample_comparison_output())
    return pipeline


@pytest.fixture
def client(compare_pipeline, monkeypatch):
    monkeypatch.setattr(api, "_pipeline", compare_pipeline)
    return TestClient(api.app)


def test_compare_pipeline_syncs_override_flag_and_logs_telemetry(compare_pipeline):
    # Even if LLM mistakenly returned has_endorsement_override=False despite an override row,
    # pipeline guarantees consistency with row statuses.
    compare_pipeline.llm = FakeLLM(
        structured_response=_sample_comparison_output(has_override_flag=False)
    )
    res = compare_pipeline.compare_documents(
        "policy_home_standard_001", "endorsement_flood_addon_001", focus="flood deductible"
    )
    assert res["has_endorsement_override"] is True
    assert res["has_conflict"] is False
    assert res["status_counts"]["endorsement_override"] == 1
    assert res["status_counts"]["only_in_b"] == 1
    assert res["status_counts"]["match"] == 1
    assert res["doc_a_type"] == "policy" and res["doc_b_type"] == "endorsement"
    assert "flood deductible" in compare_pipeline.llm.last_prompt

    m = compare_pipeline.telemetry.get_summary_metrics()
    assert m["total_queries"] == 1
    assert m["endpoint_breakdown"] == {"/compare": 1}
    assert "COMPARE:" in m["recent_queries"][0]["question"]


def test_compare_api_happy_path(client):
    r = client.post(
        "/compare",
        json={
            "doc_a": "policy_home_standard_001",
            "doc_b": "endorsement_flood_addon_001",
            "focus": "deductibles",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_a"] == "policy_home_standard_001"
    assert body["doc_b"] == "endorsement_flood_addon_001"
    assert body["has_endorsement_override"] is True
    assert len(body["rows"]) == 3
    assert body["rows"][0]["status"] == "endorsement_override"
    assert body["model"] == PRIMARY_MODEL


def test_compare_api_validation_errors(client, compare_pipeline):
    # Same document
    r = client.post("/compare", json={"doc_a": "policy_home_standard_001", "doc_b": "policy_home_standard_001"})
    assert r.status_code == 400
    # Empty doc name
    r = client.post("/compare", json={"doc_a": "  ", "doc_b": "endorsement_flood_addon_001"})
    assert r.status_code == 400
    # Unknown doc
    r = client.post("/compare", json={"doc_a": "missing_doc", "doc_b": "endorsement_flood_addon_001"})
    assert r.status_code == 404
    # LLM unavailable
    compare_pipeline.llm = None
    r = client.post("/compare", json={"doc_a": "policy_home_standard_001", "doc_b": "endorsement_flood_addon_001"})
    assert r.status_code == 503
