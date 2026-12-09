"""
ClauseIQ — RAG Pipeline
Orchestrates the full pipeline:
  ingest → embed → store → retrieve → rerank → generate → cite

Every answered query is instrumented with per-stage timings
(embed / faiss / rerank / llm / total), the model actually used,
token counts, the top rerank score and a refusal flag, and logged to
a local SQLite telemetry DB (data/telemetry.db by default).
"""

import os
import time
from collections.abc import Iterator
from pathlib import Path

from dotenv import load_dotenv

from app.ingestion.pdf_parser import extract_all_pdfs, extract_pages
from app.ingestion.cleaner import clean_pages
from app.ingestion.chunker import chunk_pages
from app.observability.telemetry import TelemetryLogger, is_refusal_answer
from app.retrieval.vector_store import VectorStore
from app.visualization.pdf_highlighter import extract_best_snippet

# Load .env so GOOGLE_API_KEY is available
load_dotenv()

NO_CONTEXT_ANSWER = "I cannot find any relevant information in the provided documents."
DEFAULT_TELEMETRY_DB = os.getenv("TELEMETRY_DB_PATH", "data/telemetry.db")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


class RAGPipeline:
    """
    End-to-end RAG pipeline for insurance policy Q&A.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest(pdf_dir="raw_pdfs_v2")
        pipeline.save("data/faiss_index")

        # Later session:
        pipeline = RAGPipeline.load("data/faiss_index")
        result = pipeline.ask("What is the deductible for flood damage?")
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gemini-flash-latest",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        retrieval_top_k: int = 20,
        reranker_top_k: int = 5,
        use_reranker: bool = True,
        api_key: str | None = None,
        skip_llm: bool = False,
        telemetry_db_path: str | Path | None = None,
        enable_telemetry: bool = True,
        embedder=None,
        reranker=None,
        llm=None,
    ):
        """
        `embedder`, `reranker` and `llm` allow dependency injection
        (used by tests to avoid loading models or calling Gemini).
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_top_k = retrieval_top_k
        self.reranker_top_k = reranker_top_k
        self.use_reranker = use_reranker

        if embedder is None:
            from app.retrieval.embedder import Embedder
            embedder = Embedder(model_name=embedding_model)
        self.embedder = embedder
        self.vector_store = VectorStore(dimension=self.embedder.dimension)

        if use_reranker and reranker is None:
            from app.retrieval.reranker import Reranker
            reranker = Reranker()
        self.reranker = reranker if use_reranker else None

        # LLM — skip for ingestion/retrieval-only eval
        self.llm = llm
        self._llm_model = llm_model
        self._api_key = api_key
        if self.llm is None and not skip_llm:
            try:
                from app.generation.llm import GeminiLLM
                self.llm = GeminiLLM(api_key=api_key, model=llm_model)
            except Exception as e:
                print(f"  LLM not available (ok for retrieval-only): {e}")

        # Telemetry — never allowed to break a query
        self.telemetry: TelemetryLogger | None = None
        if enable_telemetry:
            try:
                self.telemetry = TelemetryLogger(telemetry_db_path or DEFAULT_TELEMETRY_DB)
            except Exception as e:
                print(f"  Telemetry disabled: {e}")

    # ─── Ingestion ────────────────────────────────────────────────────────────

    def _index_pages(self, pages: list[dict], chunk_size: int, chunk_overlap: int) -> dict:
        pages = clean_pages(pages)
        chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if chunks:
            embeddings = self.embedder.embed([c["text"] for c in chunks])
            self.vector_store.add_chunks(chunks, embeddings)
        return {
            "num_pdfs": len(set(c["document"] for c in chunks)),
            "num_pages_after_cleaning": len(pages),
            "num_chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }

    def ingest(
        self,
        pdf_dir: str | Path,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        doc_type: str | None = None,
    ) -> dict:
        """
        Full ingestion of a directory: PDF → clean → chunk → embed → index.

        Args:
            pdf_dir:       Directory containing PDF files
            chunk_size:    Override default chunk size (for experiments)
            chunk_overlap: Override default overlap (for experiments)
            doc_type:      Force a doc_type for every PDF (else inferred from filename)
        """
        chunk_size = chunk_size or self.chunk_size
        chunk_overlap = chunk_overlap or self.chunk_overlap

        print("=" * 60)
        print("ClauseIQ — Starting Ingestion Pipeline")
        print("=" * 60)
        pages = extract_all_pdfs(pdf_dir)
        if doc_type:
            from app.ingestion.pdf_parser import resolve_doc_type
            pages = [{**p, "doc_type": resolve_doc_type(p["document"], doc_type)} for p in pages]
        summary = self._index_pages(pages, chunk_size, chunk_overlap)
        print(f"\nIngestion complete: {summary}")
        return summary

    def ingest_file(
        self,
        pdf_path: str | Path,
        doc_type: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict:
        """
        Ingest a single PDF. If a document with the same name is already
        indexed, its old chunks are replaced (no duplicates on re-upload).
        """
        chunk_size = chunk_size or self.chunk_size
        chunk_overlap = chunk_overlap or self.chunk_overlap
        pdf_path = Path(pdf_path)

        pages = extract_pages(pdf_path, doc_type_override=doc_type)
        replaced = self.vector_store.remove_document(pdf_path.stem)
        summary = self._index_pages(pages, chunk_size, chunk_overlap)
        summary["document"] = pdf_path.stem
        summary["doc_type"] = pages[0]["doc_type"] if pages else (doc_type or "unknown")
        summary["replaced_chunks"] = replaced
        print(f"Ingested {pdf_path.name}: {summary}")
        return summary

    # ─── Retrieval ────────────────────────────────────────────────────────────

    def retrieve_timed(
        self,
        query: str,
        filter_doc_type: str | None = None,
        filter_document: str | None = None,
    ) -> tuple[list[dict], dict]:
        """Retrieve (and optionally rerank) chunks, returning per-stage timings in ms."""
        t0 = time.perf_counter()
        query_embedding = self.embedder.embed_query(query)
        embed_ms = _ms(t0)

        t1 = time.perf_counter()
        chunks = self.vector_store.search(
            query_embedding,
            top_k=self.retrieval_top_k,
            filter_doc_type=filter_doc_type,
            filter_document=filter_document,
        )
        faiss_ms = _ms(t1)

        rerank_ms = 0.0
        if self.use_reranker and self.reranker and chunks:
            t2 = time.perf_counter()
            chunks = self.reranker.rerank(query, chunks, top_k=self.reranker_top_k)
            rerank_ms = _ms(t2)

        return chunks, {"embed_ms": embed_ms, "faiss_ms": faiss_ms, "rerank_ms": rerank_ms}

    def retrieve(
        self,
        query: str,
        filter_doc_type: str | None = None,
        filter_document: str | None = None,
    ) -> list[dict]:
        """Retrieval-only entry point (used by the eval runner; no LLM call)."""
        chunks, _ = self.retrieve_timed(query, filter_doc_type, filter_document)
        return chunks

    # ─── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _sources(chunks: list[dict], query: str = "") -> list[dict]:
        return [
            {
                "document": c["document"],
                "page": c["page"],
                "doc_type": c["doc_type"],
                "chunk_id": c.get("chunk_id"),
                "score": c.get("rerank_score", c.get("score", 0.0)),
                "snippet": extract_best_snippet(
                    c.get("text", ""), query, document=c["document"]
                ),
            }
            for c in chunks
        ]

    @staticmethod
    def _top_rerank(chunks: list[dict]) -> float | None:
        if chunks and "rerank_score" in chunks[0]:
            return float(chunks[0]["rerank_score"])
        return None

    def _require_llm(self) -> None:
        if self.llm is None:
            raise RuntimeError(
                "LLM is not available. Set GOOGLE_API_KEY in .env to enable answer generation."
            )

    def _log(self, record: dict) -> None:
        if self.telemetry is None:
            return
        try:
            self.telemetry.log_query(**record)
        except Exception as e:  # telemetry must never break answering
            print(f"  [telemetry] failed to log query: {e}")

    # ─── Query ────────────────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        filter_doc_type: str | None = None,
        filter_document: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        endpoint: str = "/ask",
    ) -> dict:
        """
        Full RAG answer: retrieve → rerank → generate (non-streaming).

        Returns the original keys (question, answer, sources, model,
        num_chunks_used) plus: timings, prompt_tokens, completion_tokens,
        top_rerank_score, is_refusal.
        """
        t_start = time.perf_counter()
        chunks, timings = self.retrieve_timed(question, filter_doc_type, filter_document)

        llm_ms = 0.0
        prompt_tokens = completion_tokens = 0
        if not chunks:
            answer = NO_CONTEXT_ANSWER
            model_used = self.llm.model if self.llm else "none"
        else:
            self._require_llm()
            t_llm = time.perf_counter()
            result = self.llm.generate(
                question=question,
                chunks=chunks,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_ms = _ms(t_llm)
            answer = result["answer"]
            model_used = result["model"]
            prompt_tokens = result.get("prompt_tokens", 0)
            completion_tokens = result.get("completion_tokens", 0)

        timings = {**timings, "llm_ms": llm_ms, "total_ms": _ms(t_start)}
        top_rerank = self._top_rerank(chunks)
        refusal = is_refusal_answer(answer)

        self._log({
            "endpoint": endpoint,
            "question": question,
            "filter_doc_type": filter_doc_type,
            "filter_document": filter_document,
            **timings,
            "model_used": model_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "num_chunks_used": len(chunks),
            "top_rerank_score": top_rerank,
            "is_refusal": refusal,
        })

        return {
            "question": question,
            "answer": answer,
            "sources": self._sources(chunks, question),
            "model": model_used,
            "num_chunks_used": len(chunks),
            "timings": timings,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "top_rerank_score": top_rerank,
            "is_refusal": refusal,
        }

    def ask_stream(
        self,
        question: str,
        filter_doc_type: str | None = None,
        filter_document: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        endpoint: str = "/ask/stream",
    ) -> Iterator[dict]:
        """
        Streaming RAG answer. Yields events:
            {"type": "sources", "sources": [...], "timings": {...}, "top_rerank_score": ...}
            {"type": "token", "text": "..."}   (0..n times)
            {"type": "done", "answer", "model", "timings", "prompt_tokens",
             "completion_tokens", "num_chunks_used", "top_rerank_score", "is_refusal"}
        The query is logged to telemetry right before the `done` event.
        """
        t_start = time.perf_counter()
        chunks, timings = self.retrieve_timed(question, filter_doc_type, filter_document)
        top_rerank = self._top_rerank(chunks)

        yield {
            "type": "sources",
            "sources": self._sources(chunks, question),
            "timings": dict(timings),
            "top_rerank_score": top_rerank,
        }

        llm_ms = 0.0
        prompt_tokens = completion_tokens = 0
        if not chunks:
            answer = NO_CONTEXT_ANSWER
            model_used = self.llm.model if self.llm else "none"
            yield {"type": "token", "text": answer}
        else:
            self._require_llm()
            t_llm = time.perf_counter()
            answer, model_used = "", self.llm.model
            for event in self.llm.generate_stream(
                question=question,
                chunks=chunks,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if event["type"] == "token":
                    yield event
                elif event["type"] == "done":
                    answer = event["answer"]
                    model_used = event["model"]
                    prompt_tokens = event.get("prompt_tokens", 0)
                    completion_tokens = event.get("completion_tokens", 0)
            llm_ms = _ms(t_llm)

        timings = {**timings, "llm_ms": llm_ms, "total_ms": _ms(t_start)}
        refusal = is_refusal_answer(answer)

        self._log({
            "endpoint": endpoint,
            "question": question,
            "filter_doc_type": filter_doc_type,
            "filter_document": filter_document,
            **timings,
            "model_used": model_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "num_chunks_used": len(chunks),
            "top_rerank_score": top_rerank,
            "is_refusal": refusal,
        })

        yield {
            "type": "done",
            "answer": answer,
            "model": model_used,
            "timings": timings,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "num_chunks_used": len(chunks),
            "top_rerank_score": top_rerank,
            "is_refusal": refusal,
        }

    # ─── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save the vector store to disk."""
        self.vector_store.save(path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        **kwargs,
    ) -> "RAGPipeline":
        """Load a previously saved pipeline from disk."""
        store = VectorStore.load(path)
        pipeline = cls(**kwargs)
        pipeline.vector_store = store
        return pipeline

    @property
    def num_documents(self) -> int:
        docs = set(c["document"] for c in self.vector_store.chunks)
        return len(docs)

    @property
    def num_chunks(self) -> int:
        return self.vector_store.total_chunks
