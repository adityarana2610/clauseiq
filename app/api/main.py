"""
ClauseIQ — FastAPI Backend
Endpoints:
  GET  /health       → system health check
  GET  /documents    → list indexed documents
  POST /upload       → ingest a PDF (persisted to data/uploaded_pdfs/)
  POST /ask          → ask a question (JSON response)
  POST /ask/stream   → ask a question (Server-Sent Events stream)
  GET  /metrics      → query observability metrics from SQLite telemetry
  GET  /documents/{document}/page/{page}?highlight=... → highlighted page PNG
  POST /compare      → structured side-by-side policy/endorsement diff matrix
  POST /check-claim  → structured claim eligibility check across all doc_types

Run with:
    uvicorn app.api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
import json
import os
import re
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from app.pipeline import RAGPipeline
from app.visualization.pdf_highlighter import (
    InvalidDocumentName,
    PageOutOfRange,
    render_highlighted_page,
    resolve_pdf_path,
)


# ─── App Setup ────────────────────────────────────────────────────────────────

# Global pipeline instance (thread-safe, preloaded on server startup)
_pipeline: RAGPipeline | None = None
_pipeline_lock = threading.Lock()
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
UPLOAD_PDF_DIR = Path(os.getenv("UPLOAD_PDF_DIR", "data/uploaded_pdfs"))
RAW_PDF_DIR = Path(os.getenv("RAW_PDF_DIR", "raw_pdfs_v2"))
VALID_DOC_TYPES = {"auto", "unknown", "policy", "endorsement", "claim", "exclusion"}


def pdf_search_dirs() -> list[Path]:
    """Uploaded PDFs take precedence over the bundled sample corpus."""
    return [UPLOAD_PDF_DIR, RAW_PDF_DIR, Path("data/raw_pdfs")]


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                if Path(FAISS_INDEX_PATH + ".faiss").exists():
                    _pipeline = RAGPipeline.load(FAISS_INDEX_PATH)
                else:
                    _pipeline = RAGPipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload FAISS + local embedding/reranker models once at startup so
    # /health and the first /ask respond immediately without racing.
    get_pipeline()
    yield


app = FastAPI(
    title="ClauseIQ API",
    description="Insurance Policy RAG System",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_filename(name: str) -> str:
    """Strip any path components and unsafe characters from an uploaded filename."""
    base = Path(name).name
    stem, suffix = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "document"
    return f"{stem}{suffix.lower()}"


def _require_index(pipeline: RAGPipeline) -> None:
    if pipeline.num_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents have been indexed yet. Upload PDFs via /upload first.",
        )


# ─── Schemas ──────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    filter_doc_type: str | None = None
    filter_document: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    model: str
    num_chunks_used: int
    # Additive observability fields (backwards-compatible)
    timings: dict[str, float] | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    top_rerank_score: float | None = None
    is_refusal: bool | None = None


class HealthResponse(BaseModel):
    status: str
    num_documents: int
    num_chunks: int


class CompareRequest(BaseModel):
    doc_a: str
    doc_b: str
    focus: str | None = None


class CompareResponse(BaseModel):
    doc_a: str
    doc_a_type: str
    doc_a_chunks: int
    doc_b: str
    doc_b_type: str
    doc_b_chunks: int
    focus: str | None = None
    executive_summary: str
    relationship: str
    has_endorsement_override: bool
    has_conflict: bool
    override_or_conflict_alerts: list[str]
    rows: list[dict]
    status_counts: dict[str, int]
    model: str
    timings: dict[str, float]
    prompt_tokens: int
    completion_tokens: int


class ClaimCheckRequest(BaseModel):
    claim_scenario: str
    policy_document: str | None = None
    endorsement_documents: list[str] | None = None


class ClaimCheckResponse(BaseModel):
    claim_scenario: str
    verdict: str
    verdict_rationale: str
    applicable_policy: str
    applicable_endorsements: list[str]
    deductible: str
    payout_cap: str
    estimated_net_payout_note: str
    waiting_period_check: dict
    triggered_exclusions: list[dict]
    required_filing_steps: list[str]
    missing_information: list[str]
    clause_reasoning: list[dict]
    retrieved_counts_by_type: dict[str, int]
    sources: list[dict]
    model: str
    timings: dict[str, float]
    prompt_tokens: int
    completion_tokens: int
    top_rerank_score: float | None = None
    num_chunks_used: int


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Root landing endpoint with links to docs and health."""
    return {
        "service": "ClauseIQ API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    """System health check — returns document and chunk counts."""
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "num_documents": pipeline.num_documents,
        "num_chunks": pipeline.num_chunks,
    }


@app.get("/documents")
def list_documents():
    """List all indexed documents with metadata."""
    pipeline = get_pipeline()
    doc_summary = {}
    for chunk in pipeline.vector_store.chunks:
        doc = chunk["document"]
        if doc not in doc_summary:
            doc_summary[doc] = {
                "document": doc,
                "doc_type": chunk["doc_type"],
                "pages": set(),
                "num_chunks": 0,
            }
        doc_summary[doc]["pages"].add(chunk["page"])
        doc_summary[doc]["num_chunks"] += 1

    result = []
    search_dirs = pdf_search_dirs()
    for doc_info in doc_summary.values():
        result.append(
            {
                **doc_info,
                "pages": sorted(doc_info["pages"]),
                "num_pages": len(doc_info["pages"]),
                "pdf_available": _pdf_available(doc_info["document"], search_dirs),
            }
        )

    return {"documents": result, "total": len(result)}


def _pdf_available(document: str, search_dirs: list[Path]) -> bool:
    try:
        return resolve_pdf_path(document, search_dirs) is not None
    except InvalidDocumentName:
        return False


@app.get(
    "/documents/{document}/page/{page}",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def render_document_page(
    document: str,
    page: int,
    highlight: str | None = Query(default=None, max_length=1000),
    dpi: int = Query(default=150, ge=72, le=220),
):
    """
    Render a PDF page as PNG, with `highlight` text marked in yellow.
    Headers: X-Highlight-Matches (regions highlighted), X-Page-Count.
    """
    if page < 1:
        raise HTTPException(status_code=400, detail="Page must be >= 1.")
    try:
        pdf_path = resolve_pdf_path(document, pdf_search_dirs())
    except InvalidDocumentName as e:
        raise HTTPException(status_code=400, detail=str(e))
    if pdf_path is None:
        raise HTTPException(status_code=404, detail=f"PDF not found for document '{document}'.")

    try:
        png, matches, total = render_highlighted_page(pdf_path, page, highlight, dpi=dpi)
    except PageOutOfRange as e:
        raise HTTPException(status_code=404, detail=str(e))

    return Response(
        content=png,
        media_type="image/png",
        headers={
            "X-Highlight-Matches": str(matches),
            "X-Page-Count": str(total),
            "Cache-Control": "public, max-age=60",
            "Access-Control-Expose-Headers": "X-Highlight-Matches, X-Page-Count",
        },
    )


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    doc_type: str = Form(default="auto"),
):
    """
    Upload and ingest a PDF into the vector store.
    The PDF is persisted to UPLOAD_PDF_DIR (needed later for page rendering),
    then parsed, chunked, embedded and added to FAISS.
    `doc_type` overrides filename-based inference unless it is "auto"/"unknown".
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_type = (doc_type or "auto").strip().lower()
    if doc_type not in VALID_DOC_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid doc_type '{doc_type}'. Use one of: {sorted(VALID_DOC_TYPES)}",
        )

    content = await file.read()
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    UPLOAD_PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = UPLOAD_PDF_DIR / _safe_filename(file.filename)
    pdf_path.write_bytes(content)

    pipeline = get_pipeline()
    override = None if doc_type in {"auto", "unknown"} else doc_type
    try:
        summary = pipeline.ingest_file(pdf_path, doc_type=override)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to ingest PDF: {e}")
    pipeline.save(FAISS_INDEX_PATH)

    return {
        "message": f"Successfully ingested {pdf_path.name}",
        "saved_path": str(pdf_path),
        "summary": summary,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Ask a question about the indexed insurance documents.
    Returns an answer with citations (document + page) and observability data.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    pipeline = get_pipeline()
    _require_index(pipeline)

    try:
        return pipeline.ask(
            question=request.question,
            filter_doc_type=request.filter_doc_type,
            filter_document=request.filter_document,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/ask/stream")
def ask_stream(request: AskRequest):
    """
    Streaming variant of /ask using Server-Sent Events.
    Event order: `sources` → `token`* → `done` (or `error`).
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    pipeline = get_pipeline()
    _require_index(pipeline)

    def event_stream():
        try:
            for event in pipeline.ask_stream(
                question=request.question,
                filter_doc_type=request.filter_doc_type,
                filter_document=request.filter_document,
            ):
                etype = event.pop("type")
                yield _sse(etype, event)
        except Exception as e:
            yield _sse("error", {"detail": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/metrics")
def metrics(limit: int = Query(default=50, ge=1, le=1000)):
    """Aggregated query observability metrics + the most recent queries."""
    pipeline = get_pipeline()
    if pipeline.telemetry is None:
        raise HTTPException(status_code=503, detail="Telemetry is disabled.")
    return pipeline.telemetry.get_summary_metrics(limit=limit)


@app.post("/compare", response_model=CompareResponse)
def compare_documents(request: CompareRequest):
    """
    Compare two indexed documents side-by-side (e.g., Base Policy vs. Endorsement,
    or Standard vs. Premium tier) using Gemini structured JSON output.
    Flags endorsement overrides and direct clause conflicts.
    """
    pipeline = get_pipeline()
    _require_index(pipeline)

    try:
        return pipeline.compare_documents(
            doc_a=request.doc_a,
            doc_b=request.doc_b,
            focus=request.focus,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Comparison generation failed ({type(e).__name__}): {e}")


@app.post("/check-claim", response_model=ClaimCheckResponse)
def check_claim(request: ClaimCheckRequest):
    """
    Evaluate claim coverage eligibility using grouped retrieval across
    policy, endorsement, exclusion, and claim procedure documents.
    Returns a structured verdict (Covered | Excluded | Conditional),
    deductible, payout cap, waiting period check, triggered exclusions,
    and clause-by-clause cited reasoning.
    """
    if not request.claim_scenario.strip():
        raise HTTPException(status_code=400, detail="Claim scenario cannot be empty.")

    pipeline = get_pipeline()
    _require_index(pipeline)

    try:
        return pipeline.check_claim(
            claim_scenario=request.claim_scenario,
            policy_document=request.policy_document,
            endorsement_documents=request.endorsement_documents,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Claim evaluation failed ({type(e).__name__}): {e}")
