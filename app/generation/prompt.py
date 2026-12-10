"""
ClauseIQ — Prompt Templates
Keeps all prompts in one place — easy to iterate during tuning.

Interview note: prompt engineering for hallucination control is a first-class
design decision. You can explain:
  - Why we explicitly say "only use context below"
  - Why we tell the model to say "I don't know" vs. making things up
  - How the UNANSWERABLE_THRESHOLD test validates the refusal behavior
"""

SYSTEM_PROMPT = """You are ClauseIQ, an expert assistant for insurance policy documents.

Your job is to answer questions accurately based ONLY on the provided policy excerpts.

Rules you MUST follow:
1. Only use information from the provided context sections below.
2. If the answer is not in the context, say: "I cannot find this information in the provided documents."
3. Do NOT hallucinate, guess, or use general insurance knowledge not present in the context.
4. Always cite your source: mention the document name and page number for each fact you state.
5. Be concise but complete.
"""

ANSWER_PROMPT_TEMPLATE = """{system}

---
CONTEXT:
{context_block}
---

QUESTION: {question}

ANSWER (cite document and page for each fact):"""


def build_context_block(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into the context block for the prompt.
    Each chunk shows its source (document + page) and text.
    """
    lines = []
    for i, chunk in enumerate(chunks, 1):
        doc = chunk.get("document", chunk.get("source_doc", "Policy Document"))
        page = chunk.get("page", "?")
        header = f"[Source {i}: {doc} — Page {page}]"
        lines.append(f"{header}\n{chunk.get('text', '').strip()}")
    return "\n\n".join(lines)



def build_answer_prompt(question: str, chunks: list[dict]) -> str:
    """Build the full prompt to send to LLM."""
    context_block = build_context_block(chunks)
    return ANSWER_PROMPT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        context_block=context_block,
        question=question,
    )


# ─── Step 3: Policy & Endorsement Comparison Prompt ───────────────────────────

COMPARE_PROMPT_TEMPLATE = """You are ClauseIQ, a senior insurance underwriting analyst.
Compare DOCUMENT A and DOCUMENT B side-by-side based ONLY on the provided excerpts.

Rules you MUST follow:
1. Ground every cell strictly in the provided text. Never invent figures, limits, or rules.
2. If a clause or dimension is absent from one document, set its value to "Not specified", its page to null, and its quote to "".
3. Choose the most accurate `status` for each row:
   - "endorsement_override": One document is an endorsement/rider that modifies, supersedes, or imposes a separate deductible, payout cap, waiting period, or exclusion onto the base policy. Clearly explain which document governs in `impact_note`.
   - "conflict": Both documents state contradictory rules/exclusions without explicit override language.
   - "difference": Two peer policies (e.g. Standard vs. Premium, Basic vs. Comprehensive) offer different tiers, limits, deductibles, or durations.
   - "match": Both documents state the same term or requirement.
   - "only_in_a" / "only_in_b": A notable clause or exclusion appears in only one of the two documents.
4. Cover all substantive dimensions found across both documents (coverage limits, deductibles, co-payments, waiting periods, claim filing deadlines, loss of use / perks, cancellation rules, and key exclusions).
5. Put the most important rows (overrides, conflicts, and major financial differences) FIRST. Limit to the 8-12 most material dimensions and keep each value/note concise (1-2 short sentences).
6. For `doc_a_quote` and `doc_b_quote`, copy a short verbatim phrase (<= 140 chars) directly from the cited page so the PDF viewer can highlight it.
{focus_block}
---
DOCUMENT A: {doc_a} (type: {doc_a_type})
{doc_a_block}
---
DOCUMENT B: {doc_b} (type: {doc_b_type})
{doc_b_block}
---

Return a valid JSON object matching the required schema."""


def _format_document_chunks(chunks: list[dict]) -> str:
    lines = []
    for chunk in chunks:
        page = chunk.get("page", "?")
        text = chunk.get("text", "").strip()
        lines.append(f"[Page {page}]\n{text}")
    return "\n\n".join(lines)


def build_compare_prompt(
    doc_a: str,
    doc_a_type: str,
    chunks_a: list[dict],
    doc_b: str,
    doc_b_type: str,
    chunks_b: list[dict],
    focus: str | None = None,
) -> str:
    """Build the structured JSON comparison prompt for two indexed documents."""
    focus_clean = (focus or "").strip()
    focus_block = (
        f"7. FOCUS PRIORITY: Pay special attention to '{focus_clean}', while still flagging any related overrides or exclusions.\n"
        if focus_clean
        else ""
    )
    return COMPARE_PROMPT_TEMPLATE.format(
        doc_a=doc_a,
        doc_a_type=doc_a_type,
        doc_a_block=_format_document_chunks(chunks_a),
        doc_b=doc_b,
        doc_b_type=doc_b_type,
        doc_b_block=_format_document_chunks(chunks_b),
        focus_block=focus_block,
    )


# ─── Step 4: Claim Coverage Eligibility Prompt ────────────────────────────────

CLAIM_CHECK_PROMPT_TEMPLATE = """You are ClauseIQ, a senior insurance claims adjudicator.
Evaluate the CLAIM SCENARIO below strictly against the retrieved policy, endorsement,
exclusion, and claims-procedure clauses.

Rules you MUST follow:
1. Ground every determination strictly in the provided excerpts. Never invent coverage, limits, or rules.
2. Check ALL FOUR groups carefully:
   - Base Policy clauses: verify peril coverage, tier limits, deductibles, co-payments, sub-limits.
   - Endorsements / Riders: check if an endorsement is required or attached, and apply any separate endorsement deductible, payout cap, waiting period, or endorsement-specific exclusions (e.g. flood exclusions for exterior property or additional living expenses).
   - Exclusion Schedules: ALWAYS audit universal exclusions AND high-risk exclusions. Note applicability thresholds stated in the documents (e.g. policies with limits under $250,000 vs. over $250,000, toxic mold even after a covered water loss, pest infestations, wear & tear, cosmetic damage, war, cyber, terrorism).
   - Claims Procedure Manuals: verify initial notice deadlines (e.g. 24 hours vs. 72 hours), filing windows, and required forms.
3. Choose the exact `verdict`:
   - "Excluded": The core peril/loss is barred by an applicable exclusion, explicitly not covered by the policy/tier, or clearly violates a mandatory waiting period.
   - "Conditional": Core coverage exists or may exist, BUT (a) some claimed sub-items are excluded while others are covered, OR (b) required prerequisites (such as whether an endorsement was purchased, whether a waiting period has elapsed, or whether notice deadlines were met) are unstated and require adjuster verification.
   - "Covered": The claimed loss is clearly covered, all stated waiting periods and conditions are satisfied, and no exclusion blocks any part of the claim.
4. If the scenario provides dollar amounts, show clear deductible and payout-cap math in `estimated_net_payout_note` (separating covered vs. excluded items).
5. Keep `clause_reasoning` focused (4-8 concise steps) and copy exact `document` identifiers, 1-indexed `page` numbers, and short verbatim `quote` snippets (<= 140 chars) from the excerpts so the PDF viewer can highlight them.
{scope_block}
---
CLAIM SCENARIO:
{claim_scenario}
---
=== [1] BASE POLICY CLAUSES ===
{policy_block}

=== [2] ENDORSEMENTS & RIDERS ===
{endorsement_block}

=== [3] EXCLUSION SCHEDULES (MUST AUDIT) ===
{exclusion_block}

=== [4] CLAIMS PROCEDURE & FILING TIMELINES ===
{claim_block}
---

Return a valid JSON object matching the required schema."""


def _format_grouped_section(chunks: list[dict]) -> str:
    if not chunks:
        return "(No indexed clauses retrieved for this category.)"
    lines = []
    for i, c in enumerate(chunks, 1):
        doc = c.get("document", "unknown")
        page = c.get("page", "?")
        lines.append(f"[{i}. {doc} — Page {page}]\n{c.get('text', '').strip()}")
    return "\n\n".join(lines)


def build_claim_check_prompt(
    claim_scenario: str,
    grouped_chunks: dict[str, list[dict]],
    policy_document: str | None = None,
    endorsement_documents: list[str] | None = None,
) -> str:
    """Build the structured JSON adjudication prompt from grouped doc_type evidence."""
    scope_lines = []
    if policy_document:
        scope_lines.append(f"- User selected base policy: {policy_document}")
    if endorsement_documents:
        scope_lines.append(f"- User indicated attached endorsement(s): {', '.join(endorsement_documents)}")
    scope_block = (
        "\nSELECTED POLICY CONTEXT:\n" + "\n".join(scope_lines) + "\n"
        if scope_lines
        else ""
    )
    return CLAIM_CHECK_PROMPT_TEMPLATE.format(
        scope_block=scope_block,
        claim_scenario=claim_scenario.strip(),
        policy_block=_format_grouped_section(grouped_chunks.get("policy", [])),
        endorsement_block=_format_grouped_section(grouped_chunks.get("endorsement", [])),
        exclusion_block=_format_grouped_section(grouped_chunks.get("exclusion", [])),
        claim_block=_format_grouped_section(grouped_chunks.get("claim", [])),
    )
