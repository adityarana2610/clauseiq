# ClauseIQ — Insurance Policy RAG System

An enterprise-grade, **zero-cost** Retrieval-Augmented Generation (RAG) workbench for insurance policy analysis, endorsement comparison, and claim eligibility auditing. Upload insurance PDFs, stream grounded answers with **visually highlighted PDF citations**, diff policies against endorsements for clause overrides, evaluate claim scenarios across exclusion schedules, and monitor per-stage latency in a local SQLite observability dashboard.

---

## Problem Statement

Insurance organizations maintain large volumes of policy, endorsement, claims procedure, and exclusion documentation, making manual review slow and error-prone. Underwriters, adjusters, and policyholders need fast, accurate answers with traceable page-level evidence — not a black-box chatbot that hallucinates coverage or misses a hidden exclusion or endorsement override.

## Solution

ClauseIQ combines two-stage local retrieval (**FAISS** + **Cross-Encoder reranking**) with **Google Gemini Flash** (with fail-fast automatic fallback to **Gemini Flash-Lite**) to deliver strictly grounded answers, structured JSON policy comparisons, and multi-document claim eligibility verdicts — backed by highlighted source pages and a 100% validated refusal guardrail.

---

## Key Capabilities

- **💬 Streaming Policy Q&A + Refusal Guardrail**: Token-by-token Server-Sent Events (`POST /ask/stream`), strict context-only prompting, and automatic refusal detection when a question is unsupported by indexed filings.
- **📑 Visual Citation Highlighting (Side-by-Side PDF Viewer)**: Query-aware clause snippet extraction paired with local `PyMuPDF` yellow-highlight rendering (`GET /documents/{document}/page/{page}`) so every cited answer, diff row, or claim exclusion opens directly to the highlighted page.
- **⚖️ Side-by-Side Policy & Endorsement Diff Matrix (`POST /compare`)**: Fetches all chunks of any two indexed documents in page order and uses Gemini structured JSON output (`response_schema`) to flag **endorsement overrides**, **clause conflicts**, and tier differences.
- **🛡️ Structured Claim Coverage Eligibility Checker (`POST /check-claim`)**: Uses a **4-bucket grouped retriever** across `policy`, `endorsement`, `exclusion`, and `claim` documents so exclusion schedules, waiting periods, and filing deadlines are always audited — returning a structured `Covered | Excluded | Conditional` verdict with deductible/payout math, triggered exclusions, and clause-by-clause cited reasoning.
- **📊 Local SQLite Observability Dashboard (`GET /metrics`)**: Instruments every query with per-stage timings (`embed_ms`, `faiss_ms`, `rerank_ms`, `llm_ms`, `total_ms`), actual model used, token counts, top rerank score, and refusal flag in `data/telemetry.db`.
- **🖤 Obsidian & Teal 3-Zone Workspace**: Responsive Streamlit workbench featuring a collapsible workspace rail, Knowledge Base upload & corpus mix bar, side-by-side PDF citation bezel, preset scenarios, and live telemetry cards.

---

## Demo

### 1. Multi-Document Policy Synthesis & Citations
Synthesizing dwelling coverage limits across distinct policy tiers simultaneously, providing exact document and page citations for every figure:

![ClauseIQ Multi-Document Synthesis](docs/assets/demo_synthesis.png)

### 2. Hallucination Refusal Guardrail
When asked out-of-scope or unanswerable queries (e.g., executive names not contained in policy filings), the system reliably refuses to guess, backed by negative reranker scores:

![ClauseIQ Refusal Guardrail](docs/assets/demo_refusal.png)

---

## Architecture

```
PDF Files (raw_pdfs_v2/ + persisted data/uploaded_pdfs/)
   │
   ▼
PyMuPDF Parser (auto or explicit doc_type) → Cleaner → Token-Based Chunker
   │
   ▼
Sentence Transformer Embeddings (all-MiniLM-L6-v2, 384-dim, local CPU)
   │
   ▼
FAISS Vector Store (IndexFlatIP cosine similarity)
   │
   ├──► Q&A (/ask, /ask/stream)
   │      Query Embed → FAISS Top-20 → Cross-Encoder Rerank Top-5 → Gemini Stream/JSON
   │      → Query-Aware Snippet → PyMuPDF Highlighted PNG (/documents/{doc}/page/{page})
   │
   ├──► Policy Diff (/compare)
   │      Full-Document Chunk Fetch (Doc A + Doc B) → Gemini Structured JSON Schema
   │      → Side-by-Side Diff Matrix + Endorsement Override & Conflict Alerts
   │
   └──► Claim Eligibility (/check-claim)
          4-Bucket Grouped Retrieval (policy · endorsement · exclusion · claim)
          → Batched Cross-Encoder Rerank → Gemini Verdict Schema (Covered | Excluded | Conditional)
   │
   ▼
SQLite Telemetry Store (data/telemetry.db → GET /metrics → Observability Dashboard)
```

Two-stage retrieval: a fast bi-encoder (FAISS) narrows candidates, then a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores them for top-1 precision. For claim adjudication, grouped retrieval guarantees that exclusion schedules and claim timelines are never crowded out by base policy chunks.

---

## Tech Stack (100% Free / Local-First)

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Backend | FastAPI + Uvicorn (SSE streaming + Pydantic v2 schemas) |
| UI | Streamlit (custom Obsidian & Teal design system) |
| PDF Parsing & Highlighting | PyMuPDF (`fitz` — extraction, `search_for`, `add_highlight_annot`, PNG rendering) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim, local CPU) |
| Vector DB | FAISS (`IndexFlatIP`, local disk persistence) |
| Reranker | Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, local CPU) |
| LLM | Google Gemini Free Tier (`google-genai` SDK: `gemini-flash-latest` with fail-fast 60s cooldown fallback to `gemini-flash-lite-latest`) |
| Observability | Python built-in `sqlite3` (`data/telemetry.db`, WAL mode) |
| Testing | `pytest` + `httpx` (74 offline mocked tests, zero live API spend) |
| Containerization | Docker + Docker Compose |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service landing metadata & route links |
| `GET` | `/health` | Health check with indexed document & chunk counts |
| `GET` | `/documents` | List indexed documents with `doc_type`, page/chunk counts & `pdf_available` |
| `GET` | `/documents/{document}/page/{page}` | Render highlighted PDF page as PNG (`?highlight=...&dpi=150`) with `X-Highlight-Matches` & `X-Page-Count` headers |
| `POST` | `/upload` | Persist uploaded PDF to `data/uploaded_pdfs/`, honor `doc_type` override, and index without duplicates |
| `POST` | `/ask` | Grounded RAG Q&A returning answer, sources with snippets, timings, tokens & refusal flag |
| `POST` | `/ask/stream` | Streaming SSE variant (`sources` → `token`* → `done`) |
| `POST` | `/compare` | Full-document structured diff matrix (`doc_a`, `doc_b`, optional `focus`) flagging overrides & conflicts |
| `POST` | `/check-claim` | Grouped 4-bucket claim eligibility check returning `Covered \| Excluded \| Conditional` verdict & cited reasoning |
| `GET` | `/metrics` | Aggregated latency (avg/P95), stage breakdown, model usage, refusal rate & recent query logs from SQLite |

---

## RAG Pipeline

1. **Ingestion** — PyMuPDF extracts text per page, preserving document name, page number, and `doc_type` (`policy`, `endorsement`, `claim`, `exclusion`; explicit override on upload or filename-inferred).
2. **Cleaning** — strips headers, footers, page numbers, and normalizes whitespace.
3. **Chunking** — token-based splitting (`tiktoken`, `cl100k_base`) with configurable size and overlap.
4. **Embedding** — each chunk converted to a 384-dim L2-normalized vector via Sentence Transformers.
5. **Retrieval** — FAISS cosine similarity search (top-20 for Q&A; 4-bucket grouped retrieval for claim checks; full-document page-ordered fetch for policy comparisons).
6. **Reranking** — cross-encoder re-scores candidates for top-1 precision.
7. **Generation & Observability** — grounded answers (streamed or JSON-schema validated) via Gemini Flash / Flash-Lite, with every request logged to local SQLite telemetry.

---

## Evaluation

A 51-question evaluation set (41 answerable, 10 deliberately unanswerable) was built against a synthetic corpus of 12 insurance documents (home/motor/health policies, endorsements, claims guidelines, exclusions) **before** any pipeline tuning began — every experiment below is measured against this fixed set.

### Retrieval Experiments

| Config | Chunk Size | Overlap | Reranker | Chunks | Recall@1 | Recall@5 | MRR | Hit Rate | Time |
|---|---|---|---|---|---|---|---|---|---|
| chunk_500 | 500 | 50 | No | 67 | 75.6% | 100.0% | 0.8679 | 100.0% | 7.2s |
| chunk_800 | 800 | 100 | No | 55 | 73.2% | 97.6% | 0.8435 | 97.6% | 5.2s |
| chunk_1200 | 1200 | 150 | No | 55 | 73.2% | 97.6% | 0.8435 | 97.6% | 5.3s |
| chunk_800_reranked | 800 | 100 | Yes | 55 | 87.8% | 97.6% | 0.9167 | 97.6% | 69.1s |
| chunk_1200_reranked | 1200 | 150 | Yes | 55 | 87.8% | 97.6% | 0.9167 | 97.6% | 71.2s |

**No single config dominates — it's a trade-off:**
- `chunk_500` maximizes **Recall@5** (100%) — best for retrieval completeness
- `chunk_800_reranked` maximizes **Recall@1 / MRR** (87.8%, 0.9167) — best for top-result precision

**Why Recall@5 stayed flat after reranking (97.6% → 97.6%):** the single retrieval miss never appeared in the initial top-20 candidate pool from Stage 1. A reranker can only reorder what the retriever surfaces — it can't rescue a document the retriever missed entirely. Chunk size tuning (`chunk_500`), not reranking, solved that Stage-1 bottleneck.

### Recall@5 by Question Category

| Question Type | Count | Hits | Recall@5 |
|---|---|---|---|
| cross_document | 5 | 5 | 100.0% |
| rephrased | 16 | 16 | 100.0% |
| simple_lookup | 20 | 20 | 100.0% |
| **Overall** | **41** | **41** | **100.0%** |

*Note: cross_document (comparison) questions are only n=5 — directionally strong, but too small a sample to generalize confidently without further testing.*

### Hallucination / Refusal Rate (Phase 3 Validated)

| Metric | Target | Result | Status |
|---|---|---|---|
| **True LLM Refusal Rate** | 9 Genuinely Unanswerable Questions | **100.0% (9/9)** | **Validated** |
| Exploratory Retrieval Proxy | Cosine Similarity < 0.40 | 40.0% (4/10) | Phase 2 Baseline |

**Key Interview Insight:**
- In Phase 2, a cosine similarity confidence threshold (< 0.40) only caught 40% of unanswerable questions because bi-encoders frequently pull tangentially related policy text.
- In Phase 3, evaluating through the full end-to-end `pipeline.ask()` with Gemini yielded a **100% (9/9)** true refusal rate (*"I cannot find this information in the provided documents"*), with top-1 rerank logits for refused queries ranging from `-8.08` to `-2.25`.
- One original unanswerable item (`UNANSWERABLE_003`, pandemic coverage) was discovered to be mislabeled — `exclusion_high_risk_002` explicitly contains the pandemic exclusion clause, which the model cited accurately.

---

## Limitations

- Evaluated against a synthetic document set rather than real-world insurance filings; retrieval quality on messier, non-uniform real PDFs (scanned pages, complex tables) is untested
- No hybrid (keyword + semantic) search — pure vector retrieval may miss exact-term matches on jargon or policy codes
- Each chat turn is evaluated independently without query-rewriting conversation memory
- FAISS `IndexFlatIP` is exact search (O(n)); fine at this corpus size, would need `IndexIVFFlat` or a managed vector DB at millions of vectors
- No authentication or document-level access control
- **Gemini Free Tier resilience**: `gemini-flash-latest` intermittently returns 429/503/504 under load; ClauseIQ fails fast (`attempts=1`) and switches to `gemini-flash-lite-latest` with a 60-second primary cooldown

## Future Work

- Hybrid search (BM25 + dense vector) for exact policy codes and insurance jargon
- Query rewriting for multi-turn conversational follow-ups
- Document-level access control / authentication
- OCR support for scanned policy PDFs
- Multimodal RAG for complex tables and embedded diagrams

---

## Setup

```bash
git clone https://github.com/adityarana2610/clauseiq.git
cd clauseiq
pip install -r requirements.txt
cp .env.example .env   # add your GOOGLE_API_KEY
```

**Ingest documents:**
```python
from app.pipeline import RAGPipeline

pipeline = RAGPipeline(chunk_size=800, use_reranker=True)
pipeline.ingest("raw_pdfs_v2")
pipeline.save("data/faiss_index")
```

**Run the API** *(use `--reload-dir app` so file watchers ignore `data/telemetry.db` and `data/uploaded_pdfs/`)*:
```bash
uvicorn app.api.main:app --reload --reload-dir app --port 8000
# Swagger docs at http://127.0.0.1:8000/docs
```

**Run the Streamlit UI:**
```bash
streamlit run ui/streamlit_app.py
# Opens at http://localhost:8501
```

**Run offline unit & integration tests (74 tests, mocked Gemini — zero quota spend):**
```bash
pytest tests -q
```

**Run with Docker:**
```bash
docker-compose -f docker/docker-compose.yml up --build
```

**Run retrieval evaluation:**
```bash
python -m app.evaluation.eval_runner \
  --index_path data/faiss_index \
  --eval_set data/eval_set.json \
  --k 5 --label best_with_rerank
```

---

## Project Structure

```
clauseiq/
├── .streamlit/
│   └── config.toml           # Obsidian & Teal Streamlit theme tokens
├── app/
│   ├── ingestion/            # PDF parsing, cleaning, token chunking
│   ├── retrieval/            # Embeddings, FAISS store, cross-encoder reranker
│   ├── generation/           # Prompts, Pydantic structured schemas, Gemini wrapper
│   ├── observability/        # Local SQLite telemetry logger & aggregations
│   ├── visualization/        # PyMuPDF query-aware snippet & page highlight renderer
│   ├── evaluation/           # Retrieval & refusal metrics + eval runner
│   ├── api/                  # FastAPI endpoints (Q&A, SSE, PDF viewer, compare, claim check, metrics)
│   └── pipeline.py           # End-to-end RAG orchestrator
├── ui/
│   ├── styles.py             # Obsidian & Teal CSS + HTML component helpers
│   └── streamlit_app.py      # 3-zone Streamlit workbench
├── tests/                    # 74 offline mocked pytest unit & API tests
├── data/                     # Eval set, local FAISS index, SQLite telemetry DB (gitignored)
├── docs/                     # Visual demo assets & screenshots
├── experiments/              # Evaluation results tables
├── docker/                   # Dockerfile & docker-compose.yml
└── requirements.txt
```
