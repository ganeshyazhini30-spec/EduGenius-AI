"""AI Learning Chatbot and Step-by-Step Doubt Solver powered by Gemini API."""

from __future__ import annotations

from typing import Any

from config import difficulty_instruction, generate_ai_response, language_instruction


def build_tutor_system_prompt(
    subject: str,
    language: str,
    difficulty: str,
    doubt_solver_mode: bool = False,
) -> str:
    """Build a pedagogical system prompt tailored to subject, language, level, and mode."""
    base = (
        f"You are EduGenius AI, an encouraging, accurate, and expert educational tutor specializing in {subject}.\n"
        f"{language_instruction(language)}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Use clear markdown formatting (headings, bullet points, bold key terms, and code/math blocks where appropriate). "
        "Always check conceptual accuracy and avoid fabricating formulas or facts."
    )
    if doubt_solver_mode:
        base += (
            "\n\nDOUBT SOLVER MODE ACTIVE: Break down the student's doubt systematically into:\n"
            "1. **Concept Identified** — What principle or theorem applies.\n"
            "2. **Step-by-Step Solution** — Clear numbered reasoning steps.\n"
            "3. **Simple Example / Intuition** — Why this works in practice.\n"
            "4. **Common Mistake to Avoid** — Typical pitfall students face.\n"
            "5. **Quick Practice Check** — One short follow-up question for the student to test understanding."
        )
    return base


def _format_conversation_context(history: list[dict[str, Any]], max_turns: int = 8) -> str:
    """Serialize recent chat turns for contextual follow-up understanding."""
    recent = history[-max_turns:] if history else []
    if not recent:
        return ""
    lines = ["Previous conversation context:"]
    for msg in recent:
        role_label = "Student" if msg.get("role") == "user" else "EduGenius AI"
        lines.append(f"{role_label}: {msg.get('content', '').strip()}")
    return "\n".join(lines)


def ask_tutor(
    question: str,
    *,
    history: list[dict[str, Any]] | None = None,
    subject: str = "General Knowledge",
    language: str = "English",
    difficulty: str = "Intermediate",
    doubt_solver_mode: bool = False,
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Generate a contextual educational answer or step-by-step doubt resolution."""
    sys_prompt = build_tutor_system_prompt(
        subject=subject,
        language=language,
        difficulty=difficulty,
        doubt_solver_mode=doubt_solver_mode,
    )

    context_block = _format_conversation_context(history or [])
    if context_block:
        full_prompt = f"{context_block}\n\nCurrent Student Question:\n{question.strip()}"
    else:
        full_prompt = f"Student Question ({subject}):\n{question.strip()}"

    return generate_ai_response(
        full_prompt,
        system_instruction=sys_prompt,
        model=model,
        api_key=api_key,
        temperature=0.45,
        max_output_tokens=2048,
    )


def get_subject_starter_prompts(subject: str) -> list[str]:
    """Return curated starter learning prompts for Subject Learning Modules."""
    starters: dict[str, list[str]] = {
        "Mathematics": [
            "Explain Quadratic Equations with real-life examples and solved steps.",
            "What is the intuition behind Derivatives and Integrals in Calculus?",
            "Summarize key Trigonometry identities and how to remember them.",
        ],
        "Physics": [
            "Explain Newton's Three Laws of Motion with everyday examples.",
            "How does Electromagnetic Induction work in generators?",
            "Difference between Work, Energy, and Power with solved problems.",
        ],
        "Chemistry": [
            "Explain Periodic Table trends (electronegativity, atomic radius, ionization energy).",
            "What is the difference between Ionic, Covalent, and Hydrogen bonds?",
            "How to balance Redox reactions step-by-step?",
        ],
        "Biology": [
            "Compare Mitosis and Meiosis cell division clearly.",
            "Explain Photosynthesis light-dependent and Calvin cycle stages.",
            "How does DNA replication work with key enzymes?",
        ],
        "Computer Science": [
            "Explain Time and Space Complexity (Big-O) with clear examples.",
            "Compare Stack, Queue, Linked List, and Hash Table.",
            "How do Operating System processes and threads differ?",
        ],
        "Programming": [
            "Explain Object-Oriented Programming (OOP) pillars in Python with code.",
            "How does Recursion work and how do we avoid infinite recursion?",
            "Explain REST APIs and JSON data handling with a clean example.",
        ],
        "English": [
            "Explain Active vs Passive Voice with clear transformation rules.",
            "How to write a strong argumentative essay with structure and transitions?",
            "Common Grammar mistakes in Tenses and Subject-Verb Agreement.",
        ],
        "Tamil": [
            "தமிழ் இலக்கணத்தில் எழுத்து, சொல், பொருள், யாப்பு, அணி விளக்கம்.",
            "சங்க இலக்கியத்தின் சிறப்புகள் மற்றும் திணைப் பகுப்பு பற்றி விளக்குக.",
            "திருக்குறள் அறத்துப்பால் முக்கிய கருத்துகளை எடுத்துக்காட்டுடன் கூறுக.",
        ],
        "History": [
            "Explain the major causes and outcomes of the Indian Independence Movement.",
            "How did the Industrial Revolution transform global society?",
            "Compare the Sangam Age and Chola Dynasty administration.",
        ],
        "Geography": [
            "Explain Plate Tectonics, earthquakes, and mountain formation.",
            "How does the Indian Monsoon system work?",
            "Difference between Weather, Climate, and Biome zones.",
        ],
        "General Knowledge": [
            "Explain how the Indian Constitution organizes Fundamental Rights and Duties.",
            "How do Central Banks control inflation using monetary policy?",
            "Key milestones in India's Space Program (ISRO).",
        ],
        "Competitive Exam Preparation": [
            "Teach high-speed Percentage and Ratio shortcuts for aptitude exams.",
            "Strategy for reading comprehension and logical reasoning in competitive tests.",
            "Key Current Affairs & Polity revision framework for UPSC/TNPSC/SSC.",
        ],
    }
    return starters.get(
        subject,
        [
            f"Give me a structured beginner-to-advanced roadmap for {subject}.",
            f"Explain the top 5 foundational concepts in {subject} with examples.",
            f"Give me 3 practice problems with step-by-step solutions in {subject}.",
        ],
    )
