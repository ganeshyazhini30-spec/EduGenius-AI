"""AI Flashcards Generator for active recall study sessions."""

from __future__ import annotations

from typing import Any

from config import difficulty_instruction, generate_ai_response, language_instruction
from utils import extract_json_from_response


def generate_flashcards(
    *,
    subject: str,
    topic: str,
    count: int = 8,
    difficulty: str = "Intermediate",
    language: str = "English",
    pdf_context: str = "",
    api_key: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Generate structured Q&A flashcards for active recall from a topic or PDF excerpt."""
    system_prompt = (
        f"You are EduGenius AI's Active-Recall Flashcard Designer for {subject}.\n"
        f"{language_instruction(language)}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Create concise, high-impact flashcards.\n"
        "Return ONLY a JSON array of objects, each with:\n"
        "- `front`: string (concise question, term, or prompt)\n"
        "- `back`: string (clear, memorable answer or definition)\n"
        "- `hint`: string (short memory cue or keyword)\n"
        "- `category`: string (subtopic tag)"
    )

    if pdf_context.strip():
        prompt = (
            f"Subject: {subject}\n"
            f"Create {count} flashcards strictly from this PDF content:\n\n{pdf_context.strip()}"
        )
    else:
        prompt = f"Subject: {subject}\nTopic: {topic}\nCreate {count} active-recall flashcards."

    raw = generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.35,
        max_output_tokens=2400,
        response_mime_type="application/json",
    )

    parsed = extract_json_from_response(raw)
    if isinstance(parsed, dict) and "flashcards" in parsed:
        parsed = parsed["flashcards"]
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("AI could not generate valid flashcards. Please try again.")

    cards: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed[:count], start=1):
        cards.append(
            {
                "id": idx,
                "front": str(item.get("front") or "").strip(),
                "back": str(item.get("back") or "").strip(),
                "hint": str(item.get("hint") or "").strip(),
                "category": str(item.get("category") or topic or subject).strip(),
                "mastered": False,
            }
        )
    return cards
