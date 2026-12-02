"""PDF validation, text extraction, and semantic-aware page chunking."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Any

from utils import ValidationError, validate_pdf_bytes


class PDFProcessingError(RuntimeError):
    """Raised when a PDF cannot be parsed, is encrypted, or has no extractable text."""


@dataclass
class PageContent:
    """Extracted text content for a single PDF page (1-indexed)."""

    page_number: int
    text: str


@dataclass
class TextChunk:
    """A retrievable text chunk tied to its exact source page number."""

    chunk_index: int
    page_number: int
    text: str


def _clean_extracted_text(raw: str) -> str:
    """Normalize line breaks and excessive whitespace while preserving paragraph structure."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Fix words hyphenated across line breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse 3+ newlines into double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse repeated spaces/tabs
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_text_from_pdf(
    file_bytes: bytes, filename: str
) -> tuple[list[PageContent], dict[str, Any]]:
    """
    Validate and extract page-by-page text from an uploaded PDF file.

    Returns:
        (pages, metadata) where metadata includes page_count, title, and total_chars.
    """
    try:
        validate_pdf_bytes(file_bytes, filename)
    except ValidationError as exc:
        raise PDFProcessingError(str(exc)) from exc

    pages: list[PageContent] = []
    page_count = 0
    doc_title = filename

    try:
        import pymupdf

        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise PDFProcessingError(
                "Unable to read this PDF. The file appears corrupted or malformed."
            ) from exc

        try:
            if doc.needs_pass or doc.is_encrypted:
                # Try empty password for owner-only permissions
                if not doc.authenticate(""):
                    raise PDFProcessingError(
                        "This PDF is password-protected. Please remove the password and upload again."
                    )

            page_count = len(doc)
            if page_count == 0:
                raise PDFProcessingError("This PDF contains zero pages.")

            meta = doc.metadata or {}
            if meta.get("title"):
                doc_title = str(meta["title"]).strip() or filename

            for idx in range(page_count):
                page = doc.load_page(idx)
                cleaned = _clean_extracted_text(page.get_text("text") or "")
                if cleaned:
                    pages.append(PageContent(page_number=idx + 1, text=cleaned))
        finally:
            doc.close()

    except ImportError:
        # Fallback to pypdf if PyMuPDF is unavailable
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except Exception as exc:
            raise PDFProcessingError(
                "Unable to read this PDF. The file appears corrupted or malformed."
            ) from exc

        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise PDFProcessingError(
                        "This PDF is password-protected. Please remove the password and upload again."
                    )
            except Exception as exc:
                raise PDFProcessingError(
                    "This PDF is password-protected. Please remove the password and upload again."
                ) from exc

        page_count = len(reader.pages)
        if page_count == 0:
            raise PDFProcessingError("This PDF contains zero pages.")

        for idx, page in enumerate(reader.pages):
            cleaned = _clean_extracted_text(page.extract_text() or "")
            if cleaned:
                pages.append(PageContent(page_number=idx + 1, text=cleaned))

    total_chars = sum(len(p.text) for p in pages)
    if total_chars < 10:
        raise PDFProcessingError(
            "No extractable text was found in this PDF. It may contain only scanned images."
        )

    metadata = {
        "page_count": page_count,
        "text_pages_count": len(pages),
        "title": doc_title,
        "total_chars": total_chars,
    }
    return pages, metadata


def _split_into_sentences(text: str) -> list[str]:
    """Split text along paragraph and sentence boundaries."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= 450:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?।\u0BE4\u0BE5])\s+", para)
            units.extend(s.strip() for s in sentences if s.strip())
    return units


def chunk_pages(
    pages: list[PageContent], chunk_size: int = 800, overlap: int = 150
) -> list[TextChunk]:
    """
    Divide extracted PDF pages into meaningful overlapping chunks while preserving page numbers.
    """
    chunks: list[TextChunk] = []
    chunk_idx = 0

    for page in pages:
        units = _split_into_sentences(page.text)
        if not units:
            continue

        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            # Handle exceptionally long single sentences/blocks by sliding window
            if len(unit) > chunk_size:
                if current_parts:
                    chunks.append(
                        TextChunk(
                            chunk_index=chunk_idx,
                            page_number=page.page_number,
                            text="\n\n".join(current_parts).strip(),
                        )
                    )
                    chunk_idx += 1
                    current_parts = []
                    current_len = 0

                step = max(100, chunk_size - overlap)
                for start in range(0, len(unit), step):
                    piece = unit[start : start + chunk_size].strip()
                    if piece:
                        chunks.append(
                            TextChunk(
                                chunk_index=chunk_idx,
                                page_number=page.page_number,
                                text=piece,
                            )
                        )
                        chunk_idx += 1
                continue

            projected = current_len + len(unit) + (2 if current_parts else 0)
            if projected > chunk_size and current_parts:
                chunk_text = "\n\n".join(current_parts).strip()
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_idx,
                        page_number=page.page_number,
                        text=chunk_text,
                    )
                )
                chunk_idx += 1

                # Keep trailing units within overlap budget for context continuity
                overlap_parts: list[str] = []
                overlap_len = 0
                for prev_unit in reversed(current_parts):
                    if overlap_len + len(prev_unit) <= overlap:
                        overlap_parts.insert(0, prev_unit)
                        overlap_len += len(prev_unit) + 2
                    else:
                        break
                current_parts = overlap_parts
                current_len = overlap_len

            current_parts.append(unit)
            current_len += len(unit) + 2

        if current_parts:
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    page_number=page.page_number,
                    text="\n\n".join(current_parts).strip(),
                )
            )
            chunk_idx += 1

    return chunks
