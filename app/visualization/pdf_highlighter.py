"""
ClauseIQ — Visual Citation Highlighting (PyMuPDF, 100% local)

  - resolve_pdf_path():        safely map a document stem → PDF on disk
  - extract_best_snippet():    pick the clause in a chunk most relevant to the query
  - render_highlighted_page(): highlight the snippet on the page and render a PNG
"""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF

# ─── Errors ───────────────────────────────────────────────────────────────────


class InvalidDocumentName(ValueError):
    """Document name contains path components or unsafe characters."""


class PageOutOfRange(IndexError):
    """Requested page does not exist in the PDF."""


# ─── PDF resolution ───────────────────────────────────────────────────────────

_SAFE_DOC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")


def validate_document_name(document: str) -> str:
    if not document or not _SAFE_DOC_RE.fullmatch(document) or ".." in document:
        raise InvalidDocumentName(f"Invalid document name: {document!r}")
    return document


def resolve_pdf_path(document: str, search_dirs: list[str | Path]) -> Path | None:
    """
    Return the PDF for `document` (a filename stem, optionally with .pdf)
    from the first directory that contains it, or None if not found.
    Directories are searched in order (uploads should come first).
    """
    validate_document_name(document)
    stem = document[:-4] if document.lower().endswith(".pdf") else document
    for d in search_dirs:
        base = Path(d)
        if not base.is_dir():
            continue
        base_resolved = base.resolve()
        candidate = (base / f"{stem}.pdf").resolve()
        if candidate.is_file() and candidate.is_relative_to(base_resolved):
            return candidate
    return None


# ─── Snippet extraction ───────────────────────────────────────────────────────

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "for", "to",
    "in", "on", "at", "by", "with", "and", "or", "what", "which", "who", "whom",
    "how", "when", "where", "why", "does", "do", "did", "this", "that", "these",
    "those", "it", "its", "my", "i", "me", "can", "will", "would", "should",
    "under", "any", "there", "if", "as", "from", "policy", "insurance", "much",
    "many", "about", "per", "have", "has", "get", "covered", "cover",
}
_HEADER_PREFIXES = ("DOCUMENT TYPE:", "POLICY IDENTIFIER:", "COVERAGE ADD-ON:", "DOCUMENT ID:")
_WORD_RE = re.compile(r"[a-z0-9$%]+")
_NUMERIC_RE = re.compile(r"\$\s?\d|\d+\s?%|\d+[- ]day|\d+[- ]month|\d+[- ]year", re.I)
_BULLET_RE = re.compile(r"^[•\-\*·▪◦]\s*$")


def _stem(word: str) -> str:
    """Crude stem: strip plural suffix, then keep a 6-char prefix
    (reimbursement/reimbursed, deductible/deductibles, excluded/exclusion → same)."""
    for suffix in ("ies", "es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    return word[:6]


def _terms(text: str) -> set[str]:
    return {_stem(w) for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def _is_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    if not letters:
        return True
    upper_ratio = sum(c.isupper() for c in letters) / len(letters)
    return upper_ratio > 0.8


def _segments(chunk_text: str) -> list[tuple[str, str]]:
    """
    Split chunk text into (sentence, current_heading) pairs.
    Wrapped PDF lines are re-joined; lone bullet glyphs and doc headers are dropped.
    """
    segments: list[tuple[str, str]] = []
    heading = ""
    buf = ""
    for raw in chunk_text.splitlines():
        line = raw.strip()
        if not line or _BULLET_RE.match(line):
            if buf:
                segments.append((buf, heading))
                buf = ""
            continue
        if line.upper().startswith(_HEADER_PREFIXES):
            continue
        if _is_heading(line):
            if buf:
                segments.append((buf, heading))
                buf = ""
            heading = line
            continue
        line = line.lstrip("•-*·▪◦ ").strip()
        if buf and not buf.endswith((".", ":", ";", "?", "!")):
            buf = f"{buf} {line}"  # wrapped continuation line
        else:
            if buf:
                segments.append((buf, heading))
            buf = line
    if buf:
        segments.append((buf, heading))

    # Split multi-sentence segments into individual sentences
    out: list[tuple[str, str]] = []
    for seg, head in segments:
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", seg):
            sent = sent.strip()
            if len(sent) >= 12:
                out.append((sent, head))
    return out


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


def extract_best_snippet(
    chunk_text: str,
    query: str = "",
    max_chars: int = 240,
    document: str | None = None,
) -> str:
    """
    Return the sentence of `chunk_text` most relevant to `query`.

    Scoring = query-term overlap with the sentence
            + 0.5 × overlap with its section heading
            + 0.5 if the query asks about amounts/periods and the sentence has one.
    Query terms that merely identify the document (e.g. "premium", "home" for
    policy_home_premium_002) are ignored — they pick the doc, not the clause.
    Falls back to the first substantive body sentence.
    """
    segments = _segments(chunk_text or "")
    if not segments:
        return _truncate(" ".join((chunk_text or "").split()), max_chars)

    q_terms = _terms(query)
    if document:
        doc_tokens = {t for t in re.split(r"[^a-z]+", document.lower()) if len(t) >= 4}
        q_terms = {t for t in q_terms if not any(t.startswith(d) or d.startswith(t) for d in doc_tokens)}
    if not q_terms:
        return _truncate(segments[0][0], max_chars)

    wants_number = bool(re.search(
        r"\b(how much|deductible|limit|cap|payout|amount|maximum|minimum|days?|months?|"
        r"waiting|period|percent|premium|cost|sum)\b", query, re.I,
    ))

    best, best_score = segments[0][0], 0.0
    for sent, head in segments:
        score = len(q_terms & _terms(sent)) + 0.5 * len(q_terms & _terms(head))
        if wants_number and _NUMERIC_RE.search(sent):
            score += 0.5
        if score > best_score:
            best, best_score = sent, score
    return _truncate(best, max_chars)


# ─── Highlight rendering ──────────────────────────────────────────────────────

HIGHLIGHT_COLOR = (1.0, 0.92, 0.23)  # warm yellow


def _clean_needle(text: str) -> str:
    text = text.rstrip("…").strip()
    return " ".join(text.split())


def _find_quads(page: fitz.Page, highlight: str) -> list:
    """Exact match first; then word-window fallback for text altered by cleaning."""
    needle = _clean_needle(highlight)
    if not needle:
        return []
    quads = page.search_for(needle, quads=True)
    if quads:
        return quads

    words = needle.split()
    if len(words) < 4:
        return []
    window = 6 if len(words) >= 6 else len(words)
    found, seen = [], set()
    i = 0
    while i <= len(words) - window:
        phrase = " ".join(words[i:i + window])
        hits = page.search_for(phrase, quads=True)
        if hits:
            for q in hits:
                key = tuple(round(v, 1) for v in q.rect)
                if key not in seen:
                    seen.add(key)
                    found.append(q)
            i += window
        else:
            i += 1
    return found


def render_highlighted_page(
    pdf_path: str | Path,
    page_num: int,
    highlight: str | None = None,
    dpi: int = 150,
) -> tuple[bytes, int, int]:
    """
    Render a 1-indexed page to PNG, highlighting `highlight` text if given.
    The PDF on disk is never modified (annotations live only in memory).

    Returns:
        (png_bytes, highlight_match_count, total_pages)
    """
    with fitz.open(str(pdf_path)) as doc:
        total = len(doc)
        if page_num < 1 or page_num > total:
            raise PageOutOfRange(f"Page {page_num} out of range (1-{total})")
        page = doc[page_num - 1]

        matches = 0
        if highlight and highlight.strip():
            quads = _find_quads(page, highlight)
            if quads:
                annot = page.add_highlight_annot(quads)
                annot.set_colors(stroke=HIGHLIGHT_COLOR)
                annot.set_opacity(0.45)
                annot.update()
                matches = len(quads)

        pix = page.get_pixmap(dpi=dpi, annots=True)
        return pix.tobytes("png"), matches, total
