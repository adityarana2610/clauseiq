"""ClauseIQ visualization package (local PyMuPDF citation rendering)."""

from app.visualization.pdf_highlighter import (
    InvalidDocumentName,
    PageOutOfRange,
    extract_best_snippet,
    render_highlighted_page,
    resolve_pdf_path,
)

__all__ = [
    "InvalidDocumentName",
    "PageOutOfRange",
    "extract_best_snippet",
    "render_highlighted_page",
    "resolve_pdf_path",
]
