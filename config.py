"""Application configuration, constants, and Google GenAI SDK wrapper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from utils import format_gemini_error

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_TITLE = "EduGenius AI"
APP_SUBTITLE = "Smart Bilingual Learning Assistant"

DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", DATA_DIR / "uploads"))
VECTOR_STORE_DIR = Path(os.getenv("VECTOR_STORE_DIR", DATA_DIR / "vector_store"))
ASSETS_DIR = BASE_DIR / "assets"
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", DATA_DIR / "edugenius.db"))

for _dir in (DATA_DIR, UPLOAD_DIR, VECTOR_STORE_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

SUPPORTED_LANGUAGES = [
    "English",
    "Tamil",
    "Bilingual (English + Tamil)",
]

DIFFICULTY_LEVELS = ["Beginner", "Intermediate", "Advanced"]

SUBJECT_CATEGORIES = [
    "Mathematics",
    "Physics",
    "Chemistry",
    "Biology",
    "Computer Science",
    "Programming",
    "English",
    "Tamil",
    "History",
    "Geography",
    "General Knowledge",
    "Competitive Exam Preparation",
    "Custom Subject",
]

AVAILABLE_MODELS = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-pro",
    "gemini-4-argon",
]

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K_RESULTS = 5


class AIConfigError(RuntimeError):
    """Raised when Gemini API credentials are missing or invalid."""


class AIServiceError(RuntimeError):
    """Raised when Gemini API returns an error or empty response."""


def _read_streamlit_secret(key_name: str) -> str:
    """Safely inspect Streamlit secrets without crashing if secrets.toml does not exist."""
    try:
        import streamlit as st

        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return ""


def get_api_key(override_key: str | None = None) -> str:
    """Resolve the Gemini API key from explicit override, environment, or Streamlit secrets."""
    candidates = [
        (override_key or "").strip(),
        (os.getenv("GEMINI_API_KEY") or "").strip(),
        (os.getenv("GOOGLE_API_KEY") or "").strip(),
        _read_streamlit_secret("GEMINI_API_KEY"),
        _read_streamlit_secret("GOOGLE_API_KEY"),
    ]
    for candidate in candidates:
        if candidate and candidate != "your_gemini_api_key_here":
            return candidate
    return ""


def create_genai_client(api_key: str | None = None) -> genai.Client:
    """Create an authenticated official Google GenAI SDK client."""
    resolved = get_api_key(api_key)
    if not resolved:
        raise AIConfigError(
            "Gemini API key is not configured. Open **Settings** in the sidebar to enter "
            "your API key or configure `GEMINI_API_KEY` in `.env`."
        )
    return genai.Client(api_key=resolved)


def language_instruction(language: str) -> str:
    """Return clear prompt formatting rules for English, Tamil, or Bilingual responses."""
    if language == "Tamil":
        return (
            "Respond strictly in clear, natural, academic Tamil (தமிழ்). "
            "Include standard English technical terms in parentheses where helpful for clarity."
        )
    if language.startswith("Bilingual"):
        return (
            "Respond bilingually with two clearly labeled sections:\n"
            "1) **English Explanation** (clear academic English)\n"
            "2) **தமிழ் விளக்கம் (Tamil Explanation)** (natural, easy-to-understand Tamil with technical terms explained)."
        )
    return "Respond in clear, structured, student-friendly English."


def difficulty_instruction(difficulty: str) -> str:
    """Return pedagogical depth guidance for the selected learning level."""
    mapping = {
        "Beginner": "Explain for a Beginner: use simple everyday language, intuitive analogies, and avoid heavy jargon.",
        "Intermediate": "Explain at an Intermediate college/high-school level: balance intuitive clarity with formal definitions and worked examples.",
        "Advanced": "Explain at an Advanced university/competitive-exam level: provide rigorous depth, derivations, edge cases, and technical precision.",
    }
    return mapping.get(difficulty, mapping["Intermediate"])


def generate_ai_response(
    prompt: str | list[Any],
    *,
    system_instruction: str = "",
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.4,
    max_output_tokens: int = 2048,
    response_mime_type: str | None = None,
) -> str:
    """
    Generate content via the official Google GenAI SDK with automatic fallback on model-not-found errors.
    """
    client = create_genai_client(api_key)
    primary_model = (model or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    config_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type

    gen_config = types.GenerateContentConfig(**config_kwargs)

    models_to_try = [primary_model] + [m for m in AVAILABLE_MODELS if m != primary_model]
    last_exc: Exception | None = None

    for idx, candidate_model in enumerate(models_to_try):
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=gen_config,
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return text
            raise AIServiceError("The AI model returned an empty response. Please rephrase and try again.")
        except AIConfigError:
            raise
        except Exception as exc:
            last_exc = exc
            err_lower = str(exc).lower()
            # Retry next model only if this model name is unavailable/not found
            if idx < len(models_to_try) - 1 and (
                "404" in err_lower or "not found" in err_lower or "is not supported" in err_lower
            ):
                continue
            raise AIServiceError(format_gemini_error(exc)) from exc

    raise AIServiceError(format_gemini_error(last_exc or RuntimeError("Model invocation failed.")))


def test_api_connection(api_key: str | None = None, model: str | None = None) -> tuple[bool, str]:
    """Verify Gemini API connectivity and return (success, human-readable status)."""
    try:
        reply = generate_ai_response(
            "Reply with exactly: EduGenius AI connected successfully.",
            model=model,
            api_key=api_key,
            temperature=0.0,
            max_output_tokens=64,
        )
        return True, f"Connection successful! Model response: {reply}"
    except Exception as exc:
        return False, str(exc)


def list_live_gemini_models(api_key: str | None = None) -> list[str]:
    """Fetch available generateContent-capable model IDs from Gemini API."""
    client = create_genai_client(api_key)
    models: list[str] = []
    for m in client.models.list():
        name = getattr(m, "name", "") or ""
        if name.startswith("models/"):
            name = name[len("models/") :]
        if "gemini" in name.lower():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                models.append(name)
    return sorted(set(models)) or AVAILABLE_MODELS
