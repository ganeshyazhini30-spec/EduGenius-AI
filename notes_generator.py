"""Smart Notes Generator & Important Exam Questions Generator."""

from __future__ import annotations

from config import difficulty_instruction, generate_ai_response, language_instruction


def generate_smart_notes(
    *,
    subject: str,
    topic: str,
    source_text: str = "",
    note_style: str = "Comprehensive Study Notes",
    difficulty: str = "Intermediate",
    language: str = "English",
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Convert lengthy material or a topic into concise, exam-ready study notes."""
    system_prompt = (
        f"You are EduGenius AI's Smart Notes Architect specializing in {subject}.\n"
        f"{language_instruction(language)}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Structure the notes cleanly in Markdown with:\n"
        "1. **Topic Overview** (2–3 crisp sentences)\n"
        "2. **Core Concepts & Definitions** (bullet points with bold terms)\n"
        "3. **Key Formulas / Rules / Syntax** (if applicable)\n"
        "4. **Illustrative Example**\n"
        "5. **Memory Aids & Quick Revision Sheet**\n"
        "6. **Likely Exam Questions (2-mark & 5-mark)**"
    )

    if source_text.strip():
        prompt = (
            f"Subject: {subject}\n"
            f"Topic Title: {topic}\n"
            f"Style: {note_style}\n\n"
            f"Condense the following lengthy study content into clear, high-retention notes:\n\n{source_text.strip()}"
        )
    else:
        prompt = (
            f"Subject: {subject}\n"
            f"Topic: {topic}\n"
            f"Style: {note_style}\n"
            "Generate complete, structured, high-retention study notes."
        )

    return generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.35,
        max_output_tokens=2600,
    )
