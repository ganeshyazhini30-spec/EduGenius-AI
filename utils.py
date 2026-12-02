"""Utility helpers for input validation, JSON parsing, TTS, and safe error formatting."""

from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


class ValidationError(ValueError):
    """Raised when user input or uploaded file fails validation."""


def validate_non_empty(value: str | None, field_name: str = "Input") -> str:
    """Validate that a string input is non-empty after stripping whitespace."""
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValidationError(f"{field_name} cannot be empty. Please enter a valid value.")
    return cleaned


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and invalid characters."""
    base = Path(filename).name
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return sanitized or "document.pdf"


def validate_pdf_bytes(file_bytes: bytes, filename: str) -> None:
    """Validate uploaded PDF extension, size, and magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValidationError("Invalid file type. Only PDF (.pdf) files are supported.")
    if not file_bytes:
        raise ValidationError("The uploaded PDF file is empty.")
    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        raise ValidationError("File size exceeds the 50 MB limit. Please upload a smaller PDF.")
    if not file_bytes.lstrip()[:5].startswith(b"%PDF-"):
        raise ValidationError("Invalid or corrupted PDF file header. Please upload a valid PDF.")


def extract_json_from_response(raw_text: str) -> Any:
    """Extract and parse JSON from an LLM response, stripping markdown fences if present."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response received from AI model.")

    text = raw_text.strip()

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Attempt to locate the outermost JSON object or array
        obj_start = text.find("{")
        arr_start = text.find("[")
        candidates: list[tuple[int, str, str]] = []
        if obj_start != -1:
            candidates.append((obj_start, "{", "}"))
        if arr_start != -1:
            candidates.append((arr_start, "[", "]"))
        candidates.sort(key=lambda item: item[0])

        for start_idx, _, end_char in candidates:
            end_idx = text.rfind(end_char)
            if end_idx > start_idx:
                snippet = text[start_idx : end_idx + 1]
                try:
                    return json.loads(snippet)
                except json.JSONDecodeError:
                    continue
        raise ValueError("Could not parse structured JSON from AI response.")


def format_gemini_error(exc: Exception) -> str:
    """Convert Gemini / network exceptions into clean, user-friendly messages without leaking secrets."""
    msg = str(exc)
    lower = msg.lower()

    if "api_key" in lower or "api key" in lower or "401" in lower or "403" in lower or "permission_denied" in lower or "unauthenticated" in lower:
        return (
            "Invalid or missing Gemini API key. Please enter a valid Gemini API key in "
            "**Settings** or set `GEMINI_API_KEY` in your `.env` file."
        )
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower or "rate limit" in lower:
        return (
            "Gemini API quota or rate limit reached. Please wait a moment and try again, "
            "or switch to a lighter model in **Settings**."
        )
    if "404" in lower or "not found" in lower or "is not supported" in lower:
        return (
            "The selected Gemini model is unavailable or deprecated. Please select another "
            "model in **Settings** (e.g., `gemini-2.5-flash` or `gemini-3.5-flash-lite`)."
        )
    if "timeout" in lower or "timed out" in lower or "connection" in lower or "dns" in lower or "getaddrinfo" in lower or "unavailable" in lower:
        return (
            "Network or service connection issue while contacting the Gemini API. "
            "Please check your internet connection and try again."
        )
    return "An unexpected AI service error occurred. Please try again or check your Settings."


def clean_markdown_for_speech(text: str) -> str:
    """Strip markdown syntax so Text-to-Speech reads naturally."""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[#*_~>|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def text_to_speech_bytes(text: str, language: str = "English") -> tuple[bytes | None, str | None]:
    """Generate MP3 audio bytes using gTTS for English or Tamil text."""
    cleaned = clean_markdown_for_speech(text)
    if not cleaned:
        return None, "Nothing to read aloud."

    # Keep speech concise enough for responsive TTS synthesis
    if len(cleaned) > 2500:
        cleaned = cleaned[:2500] + "..."

    # Detect Tamil Unicode characters when Bilingual is selected
    has_tamil = bool(re.search(r"[\u0B80-\u0BFF]", cleaned))
    lang_code = "ta" if ("Tamil" in language and (language == "Tamil" or has_tamil)) or has_tamil else "en"

    try:
        from gtts import gTTS

        buf = io.BytesIO()
        tts = gTTS(text=cleaned, lang=lang_code, slow=False)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read(), None
    except Exception as exc:
        return None, f"Text-to-Speech unavailable right now ({type(exc).__name__}). Ensure internet access is active."


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO timestamp into a human-friendly date/time string."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return iso_str


def truncate_text(text: str, max_len: int = 160) -> str:
    """Truncate text cleanly at word boundary."""
    text = (text or "").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rsplit(" ", 1)[0] + "..."
