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
