"""
ClauseIQ — Structured Output Schemas (Pydantic)
Passed directly to Gemini's `response_schema` with `response_mime_type="application/json"`.
Shared by Step 3 (Policy & Endorsement Diff Matrix) and future Step 4 (Claim Checker).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ComparisonStatus = Literal[
    "match",
    "difference",
    "endorsement_override",
    "conflict",
    "only_in_a",
    "only_in_b",
]

DocumentRelationship = Literal[
    "peer_policies",
    "policy_and_endorsement",
    "policy_and_exclusion",
    "other_pair",
]


class ComparisonRow(BaseModel):
    """Single clause/dimension compared side-by-side across two documents."""

    category: str = Field(
        description="High-level category such as 'Coverage Limits', 'Deductibles', "
        "'Waiting Period', 'Exclusions', 'Claim Filing', or 'Loss of Use'."
    )
    dimension: str = Field(
        description="Specific policy term or clause compared (e.g. 'Flood Damage Deductible')."
    )
    status: ComparisonStatus = Field(
        description=(
            "'match' if both specify identical terms; "
            "'difference' if two peer policies differ in limits/terms; "
            "'endorsement_override' if an endorsement/rider modifies, supersedes, or adds "
            "a separate deductible/waiting period/exclusion over the base policy; "
            "'conflict' if two clauses directly contradict each other without clear override hierarchy; "
            "'only_in_a' or 'only_in_b' if present in only one document."
        )
    )
    doc_a_value: str = Field(
        description="Concise extracted value or rule from Document A, or 'Not specified'."
    )
    doc_a_page: int | None = Field(
        default=None,
        description="1-indexed page number in Document A where this appears, or null if absent.",
    )
    doc_a_quote: str = Field(
        default="",
        description="Short verbatim phrase (<= 160 chars) from Document A for PDF highlighting, or empty string.",
    )
    doc_b_value: str = Field(
        description="Concise extracted value or rule from Document B, or 'Not specified'."
    )
    doc_b_page: int | None = Field(
        default=None,
        description="1-indexed page number in Document B where this appears, or null if absent.",
    )
    doc_b_quote: str = Field(
        default="",
        description="Short verbatim phrase (<= 160 chars) from Document B for PDF highlighting, or empty string.",
    )
    impact_note: str = Field(
        description="One-sentence underwriting/policyholder explanation, noting which document governs when overridden."
    )


class PolicyComparisonOutput(BaseModel):
    """Top-level structured comparison matrix returned by Gemini JSON mode."""

    executive_summary: str = Field(
        description="2-3 sentence grounded summary highlighting the most important differences, overrides, or conflicts."
    )
    relationship: DocumentRelationship = Field(
        description="Structural relationship between Document A and Document B."
    )
    has_endorsement_override: bool = Field(
        description="True if any row represents an endorsement/rider modifying or overriding a base policy term."
    )
    has_conflict: bool = Field(
        description="True if any row represents a direct contradiction or exclusion conflict between the two documents."
    )
    override_or_conflict_alerts: list[str] = Field(
        default_factory=list,
        description="Concise bullet alerts for every endorsement override or clause conflict with page citations.",
    )
    rows: list[ComparisonRow] = Field(
        description="Ordered side-by-side comparison rows covering all substantive terms in both documents."
    )


# ─── Step 4: Structured Claim Coverage Eligibility Checker ────────────────────

ClaimVerdictStatus = Literal["Covered", "Excluded", "Conditional"]
WaitingPeriodStatus = Literal["satisfied", "violated", "unknown_needs_verification", "not_applicable"]
ExclusionSeverity = Literal["blocks_entire_claim", "blocks_partial_items", "potential_watchout"]
ReasoningStepType = Literal[
    "base_coverage",
    "endorsement_check",
    "waiting_period",
    "exclusion_audit",
    "financial_terms",
    "filing_requirements",
]


class WaitingPeriodCheck(BaseModel):
    """Structured waiting period verification for a claim scenario."""

    applicable: bool = Field(
        description="True if a policy or endorsement waiting period applies to this peril or condition."
    )
    period_required: str = Field(
        description="Exact required waiting period (e.g. '30 days from endorsement purchase') or 'None specified'."
    )
    status: WaitingPeriodStatus = Field(
        description=(
            "'satisfied' if scenario facts prove the waiting period elapsed; "
            "'violated' if loss occurred during the waiting period; "
            "'unknown_needs_verification' if a waiting period applies but purchase/effective date is unstated; "
            "'not_applicable' if no waiting period applies."
        )
    )
    details: str = Field(
        description="Grounded 1-sentence explanation citing document and page."
    )


class TriggeredExclusion(BaseModel):
    """Exclusion clause triggered by part or all of the claim scenario."""

    exclusion_name: str = Field(
        description="Short name of the exclusion (e.g. 'Toxic Mold Exclusion', 'Pest Infestations')."
    )
    severity: ExclusionSeverity = Field(
        description=(
            "'blocks_entire_claim' if the core loss is excluded; "
            "'blocks_partial_items' if specific sub-items (e.g. mold or hotel stay) are excluded; "
            "'potential_watchout' if an exclusion may apply depending on adjuster verification."
        )
    )
    document: str = Field(description="Exact source document identifier.")
    page: int = Field(description="1-indexed page number in the source document.")
    quote: str = Field(
        default="",
        description="Short verbatim phrase (<= 140 chars) from that page for PDF highlighting.",
    )
    explanation: str = Field(
        description="1-sentence explanation of how this exclusion applies to the claim."
    )


class ClauseReasoningStep(BaseModel):
    """Single cited step in the clause-by-clause claim adjudication chain."""

    step_type: ReasoningStepType = Field(description="Stage of claim eligibility review.")
    title: str = Field(description="Concise heading for this clause check.")
    finding: str = Field(description="Grounded 1-2 sentence determination based strictly on the clause.")
    document: str = Field(description="Exact source document identifier.")
    page: int = Field(description="1-indexed page number in the source document.")
    quote: str = Field(
        default="",
        description="Short verbatim phrase (<= 140 chars) from that page for PDF highlighting.",
    )


class ClaimEligibilityOutput(BaseModel):
    """Structured coverage verdict returned by Gemini JSON mode for POST /check-claim."""

    verdict: ClaimVerdictStatus = Field(
        description=(
            "'Covered' if the claimed loss is covered, stated waiting periods are satisfied, and no exclusion blocks it; "
            "'Excluded' if the core peril is excluded, not covered, or violates a mandatory waiting period; "
            "'Conditional' if core damage may be covered but partial claimed items are excluded or prerequisites "
            "(endorsement attachment, waiting period dates, forms/timelines) must be verified."
        )
    )
    verdict_rationale: str = Field(
        description="2-3 sentence executive claim decision grounded strictly in the cited clauses."
    )
    applicable_policy: str = Field(
        description="Primary base policy document identifier evaluated, or 'Unspecified'."
    )
    applicable_endorsements: list[str] = Field(
        default_factory=list,
        description="Endorsement document identifiers applied or required for coverage.",
    )
    deductible: str = Field(
        description="Exact applicable deductible (noting any endorsement override), or 'Not applicable / Not specified'."
    )
    payout_cap: str = Field(
        description="Exact payout limit / sub-limits and co-payments, or 'Not applicable / Not specified'."
    )
    estimated_net_payout_note: str = Field(
        description="Transparent calculation of covered loss minus deductible capped at payout limit if dollar amounts appear in the scenario, else 'No loss amount specified in scenario'."
    )
    waiting_period_check: WaitingPeriodCheck
    triggered_exclusions: list[TriggeredExclusion] = Field(
        default_factory=list,
        description="Every exclusion clause triggered by all or part of the claim scenario.",
    )
    required_filing_steps: list[str] = Field(
        default_factory=list,
        description="Actionable notice deadlines (e.g. 24h/72h), filing windows, and required claim forms with citations.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Facts an adjuster still needs to confirm before final payout, or empty list.",
    )
    clause_reasoning: list[ClauseReasoningStep] = Field(
        description="Ordered 4-8 step clause-by-clause audit chain covering coverage, endorsements, waiting periods, exclusions, financial terms, and filing rules."
    )
