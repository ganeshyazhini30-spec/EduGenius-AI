"""Bilingual AI Learning Engine (Tamil + English) with translation, examples, and bilingual notes."""

from __future__ import annotations

from typing import Any

from config import difficulty_instruction, generate_ai_response, language_instruction


def bilingual_chat(
    user_query: str,
    *,
    history: list[dict[str, Any]] | None = None,
    response_language: str = "Bilingual (English + Tamil)",
    difficulty: str = "Intermediate",
    subject: str = "General Knowledge",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Answer questions asked in Tamil, English, or Tanglish with bilingual pedagogical clarity."""
    system_prompt = (
        f"You are EduGenius AI's Bilingual Tamil-English Educator for {subject}.\n"
        "Students may ask questions in English, Tamil (தமிழ்), or romanized Tamil (Tanglish).\n"
        f"{language_instruction(response_language)}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Always explain difficult academic/technical topics using simple real-life analogies and examples. "
        "When writing Tamil, use accurate, natural Tamil script (தமிழ்) alongside key English terms in parentheses so students succeed in exams."
    )

    recent = (history or [])[-8:]
    if recent:
        ctx = "\n".join(
            f"{'Student' if m.get('role') == 'user' else 'Tutor'}: {m.get('content', '').strip()}"
            for m in recent
        )
        prompt = f"Conversation History:\n{ctx}\n\nStudent Message:\n{user_query.strip()}"
    else:
        prompt = user_query.strip()

    return generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.45,
        max_output_tokens=2048,
    )


def translate_technical_concept(
    concept_or_text: str,
    *,
    direction: str = "English → Tamil",
    subject: str = "General Knowledge",
    difficulty: str = "Intermediate",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Translate and explain a technical concept between English and Tamil with examples & glossary."""
    system_prompt = (
        "You are an expert academic bilingual translator and tutor fluent in both English and Tamil (தமிழ்).\n"
        f"Subject domain: {subject}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Format your output clearly in Markdown with these sections:\n"
        "1. **Direct Translation & Key Term** (with pronunciation/transliteration)\n"
        "2. **Clear Concept Explanation** (in both English and Tamil)\n"
        "3. **Simple Real-World Example / Analogy**\n"
        "4. **Key Bilingual Vocabulary Table** (English Term | Tamil Term | Meaning)"
    )

    prompt = (
        f"Translation Direction: {direction}\n"
        f"Concept or Technical Text:\n{concept_or_text.strip()}"
    )

    return generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.35,
        max_output_tokens=2048,
    )


def generate_bilingual_notes(
    topic: str,
    *,
    subject: str = "General Knowledge",
    difficulty: str = "Intermediate",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Generate comprehensive side-by-side bilingual study notes and summary in English and Tamil."""
    system_prompt = (
        f"You are an expert bilingual study guide author for {subject}.\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Create structured bilingual study notes containing:\n"
        "1. **Topic Overview (English & தமிழ்)**\n"
        "2. **Core Concepts & Definitions (with Tamil equivalents)**\n"
        "3. **Important Formulas / Key Points**\n"
        "4. **Simple Worked Example**\n"
        "5. **Quick Bilingual Summary (சுருக்கமான குறிப்புகள்)**"
    )

    prompt = f"Generate bilingual study notes (English + Tamil) for the topic: {topic.strip()}"
    return generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.4,
        max_output_tokens=2400,
    )
