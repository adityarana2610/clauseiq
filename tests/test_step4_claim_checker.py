"""
Step 4 tests — Grouped doc_type retriever + Structured Claim Coverage Eligibility Checker.
100% offline: Gemini client, embedder, and reranker are mocked (zero API quota used).
"""

import pytest
from fastapi.testclient import TestClient
from google import genai
from google.genai import _transformers

import app.api.main as api
from app.generation.llm import PRIMARY_MODEL
from app.generation.prompt import build_claim_check_prompt
from app.generation.schemas import (
    ClaimEligibilityOutput,
    ClauseReasoningStep,
    TriggeredExclusion,
    WaitingPeriodCheck,
)
from tests.conftest import FakeLLM


def _sample_claim_output(verdict: str = "Conditional") -> ClaimEligibilityOutput:
    return ClaimEligibilityOutput(
        verdict=verdict,
        verdict_rationale=(
            "Structural flood wall repairs ($35,000) are covered under the Flood Endorsement "
            "(subject to the separate $5,000 deductible), but toxic mold remediation ($12,000) "
            "and flood hotel costs ($3,000) are explicitly excluded."
        ),
        applicable_policy="policy_home_premium_002",
        applicable_endorsements=["endorsement_flood_addon_001"],
        deductible="$5,000 separate annual flood deductible (overrides base $1,000 structural deductible)",
        payout_cap="$50,000 per incident (Flood Endorsement cap)",
        estimated_net_payout_note="$35,000 covered structural repairs - $5,000 flood deductible = $30,000 net payout ($12,000 mold & $3,000 hotel excluded).",
        waiting_period_check=WaitingPeriodCheck(
            applicable=True,
            period_required="30-day waiting period from purchase",
            status="satisfied",
            details="45 days elapsed since endorsement purchase, satisfying the 30-day requirement (endorsement_flood_addon_001, p.1).",
        ),
        triggered_exclusions=[
            TriggeredExclusion(
                exclusion_name="Toxic Mold Exclusion",
                severity="blocks_partial_items",
                document="exclusion_high_risk_002",
                page=1,
                quote="linked to the presence of mold, mildew, or toxic fungi in the dwelling, even if caused by a covered water loss",
                explanation="High-risk exclusion bars toxic mold remediation even when triggered by covered floodwater.",
            ),
            TriggeredExclusion(
                exclusion_name="Flood Additional Living Expenses Exclusion",
                severity="blocks_partial_items",
                document="endorsement_flood_addon_001",
                page=1,
                quote="Additional living expenses or loss of use due to flood",
                explanation="Flood endorsement specifically excludes hotel/living expenses caused by flood.",
            ),
        ],
        required_filing_steps=[
            "Provide initial notice within 72 hours (claim_process_timeline_002, p.1).",
            "Submit Form 99-C and supporting assessments within 60 days (claim_process_timeline_002, p.1).",
        ],
        missing_information=["Confirm Form 10-HP / Form 99-C submission with repair estimates."],
        clause_reasoning=[
            ClauseReasoningStep(
                step_type="endorsement_check",
                title="Flood Endorsement Coverage & Deductible",
                finding="Covers direct physical flood loss up to $50,000 with a separate $5,000 deductible.",
                document="endorsement_flood_addon_001",
                page=1,
                quote="A separate and distinct $5,000 annual deductible applies specifically to flood damage claims.",
            ),
            ClauseReasoningStep(
                step_type="exclusion_audit",
                title="High-Risk Toxic Mold Exclusion",
                finding="Applies to premium policies over $250,000 and excludes mold even after covered water loss.",
                document="exclusion_high_risk_002",
                page=1,
                quote="TOXIC MOLD: Any remediation, removal, or resulting bodily injury claims",
            ),
        ],
    )


@pytest.fixture
def claim_pipeline(pipeline):
    """Add rich chunks across all 4 doc_types so grouped retrieval has all buckets populated."""
    extra = [
        {"text": "Premium Homeowners Policy dwelling limit $750,000, structural deductible $1,000.",
         "document": "policy_home_premium_002", "page": 1, "doc_type": "policy",
         "chunk_id": "policy_home_premium_002_p1_c0", "tokens": 16},
        {"text": "Flood Endorsement: $50,000 payout cap, separate $5,000 deductible, 30-day waiting period, excludes additional living expenses.",
         "document": "endorsement_flood_addon_001", "page": 1, "doc_type": "endorsement",
         "chunk_id": "endorsement_flood_addon_001_p1_c0", "tokens": 22},
        {"text": "Natural Disaster Endorsement: Earthquake coverage up to $150,000, $7,500 deductible, 14-day waiting period.",
         "document": "endorsement_natural_disaster_002", "page": 1, "doc_type": "endorsement",
         "chunk_id": "endorsement_natural_disaster_002_p1_c0", "tokens": 18},
        {"text": "High-risk exclusions for policies over $250,000: Toxic mold remediation is excluded even if caused by a covered water loss.",
         "document": "exclusion_high_risk_002", "page": 1, "doc_type": "exclusion",
         "chunk_id": "exclusion_high_risk_002_p1_c0", "tokens": 24},
        {"text": "Premium claims timeline: initial notice within 72 hours, Form 99-C within 60 days.",
         "document": "claim_process_timeline_002", "page": 1, "doc_type": "claim",
         "chunk_id": "claim_process_timeline_002_p1_c0", "tokens": 16},
    ]
    pipeline.vector_store.add_chunks(extra, pipeline.embedder.embed([c["text"] for c in extra]))
    pipeline.llm = FakeLLM(structured_response=_sample_claim_output("Conditional"))
    return pipeline


@pytest.fixture
def client(claim_pipeline, monkeypatch):
    monkeypatch.setattr(api, "_pipeline", claim_pipeline)
    return TestClient(api.app)


# ─── Schema & Prompt Tests ────────────────────────────────────────────────────

def test_claim_schema_transforms_cleanly_for_gemini():
    """Verify google-genai's local schema transformer accepts ClaimEligibilityOutput offline."""
    fake_client = genai.Client(api_key="dummy")
    schema = _transformers.t_schema(fake_client, ClaimEligibilityOutput)
    for field in (
        "verdict", "deductible", "payout_cap", "waiting_period_check",
        "triggered_exclusions", "clause_reasoning",
    ):
        assert field in schema.properties


def test_build_claim_check_prompt_contains_all_four_buckets():
    grouped = {
        "policy": [{"document": "policy_home_premium_002", "page": 1, "text": "Dwelling $750k"}],
        "endorsement": [{"document": "endorsement_flood_addon_001", "page": 1, "text": "30-day wait"}],
        "exclusion": [{"document": "exclusion_high_risk_002", "page": 1, "text": "No toxic mold"}],
        "claim": [{"document": "claim_process_timeline_002", "page": 1, "text": "Notice in 72h"}],
    }
    prompt = build_claim_check_prompt(
        "Flood + mold damage", grouped,
        policy_document="policy_home_premium_002",
        endorsement_documents=["endorsement_flood_addon_001"],
    )
    assert "BASE POLICY CLAUSES" in prompt
    assert "ENDORSEMENTS & RIDERS" in prompt
    assert "EXCLUSION SCHEDULES" in prompt
    assert "CLAIMS PROCEDURE & FILING TIMELINES" in prompt
    assert "policy_home_premium_002" in prompt
    assert "endorsement_flood_addon_001" in prompt


# ─── Grouped Retriever Tests ──────────────────────────────────────────────────

def test_grouped_retriever_guarantees_all_four_doc_types(claim_pipeline):
    grouped, flat, timings = claim_pipeline.retrieve_grouped_by_doc_type(
        "Basement flood caused structural damage and toxic mold remediation"
    )
    for dt in ("policy", "endorsement", "exclusion", "claim"):
        assert len(grouped[dt]) >= 1, f"Missing bucket {dt}"
    assert len(flat) == sum(len(v) for v in grouped.values())
    assert set(timings) == {"embed_ms", "faiss_ms", "rerank_ms"}


def test_grouped_retriever_respects_policy_and_endorsement_scope(claim_pipeline):
    grouped, _, _ = claim_pipeline.retrieve_grouped_by_doc_type(
        "Flood damage",
        policy_document="policy_home_premium_002",
        endorsement_documents=["endorsement_flood_addon_001"],
    )
    assert all(c["document"] == "policy_home_premium_002" for c in grouped["policy"])
    assert all(c["document"] == "endorsement_flood_addon_001" for c in grouped["endorsement"])
    # Exclusions and claim manuals are still audited!
    assert len(grouped["exclusion"]) >= 1
    assert len(grouped["claim"]) >= 1


def test_grouped_retriever_unknown_docs_raise_key_error(claim_pipeline):
    with pytest.raises(KeyError):
        claim_pipeline.retrieve_grouped_by_doc_type("flood", policy_document="no_such_policy")
    with pytest.raises(KeyError):
        claim_pipeline.retrieve_grouped_by_doc_type("flood", endorsement_documents=["no_such_rider"])


# ─── Pipeline & FastAPI /check-claim Tests ────────────────────────────────────

@pytest.mark.parametrize("verdict", ["Covered", "Excluded", "Conditional"])
def test_check_claim_api_verdicts_and_telemetry(client, claim_pipeline, verdict):
    claim_pipeline.llm = FakeLLM(structured_response=_sample_claim_output(verdict))
    r = client.post(
        "/check-claim",
        json={
            "claim_scenario": "Basement flood 45 days after purchase with $35,000 structural + $12,000 mold.",
            "policy_document": "policy_home_premium_002",
            "endorsement_documents": ["endorsement_flood_addon_001"],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == verdict
    assert body["model"] == PRIMARY_MODEL
    assert body["waiting_period_check"]["status"] == "satisfied"
    assert len(body["triggered_exclusions"]) == 2
    assert len(body["clause_reasoning"]) == 2
    assert all(body["retrieved_counts_by_type"][dt] >= 1 for dt in ("policy", "endorsement", "exclusion", "claim"))
    assert all("snippet" in s for s in body["sources"])

    m = claim_pipeline.telemetry.get_summary_metrics()
    assert m["endpoint_breakdown"].get("/check-claim", 0) >= 1


def test_check_claim_api_error_paths(client, claim_pipeline):
    assert client.post("/check-claim", json={"claim_scenario": "   "}).status_code == 400
    assert client.post(
        "/check-claim",
        json={"claim_scenario": "Flood damage", "policy_document": "missing_policy"},
    ).status_code == 404
    assert client.post(
        "/check-claim",
        json={"claim_scenario": "Flood damage", "endorsement_documents": ["missing_rider"]},
    ).status_code == 404

    claim_pipeline.llm = None
    assert client.post("/check-claim", json={"claim_scenario": "Flood damage"}).status_code == 503
