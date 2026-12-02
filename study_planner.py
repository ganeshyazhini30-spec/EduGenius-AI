"""AI Study Planner for personalized exam & learning schedules."""

from __future__ import annotations

from datetime import date
from typing import Any

from config import difficulty_instruction, generate_ai_response, language_instruction
from utils import extract_json_from_response


def generate_study_plan(
    *,
    goal: str,
    subjects: list[str],
    target_date: date,
    daily_hours: float,
    weak_areas: str = "",
    difficulty: str = "Intermediate",
    language: str = "English",
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate a personalized, structured day-by-day / phase-based study schedule."""
    days_remaining = max(1, (target_date - date.today()).days)
    schedule_horizon = min(days_remaining, 14)

    system_prompt = (
        "You are EduGenius AI's Academic Coach & Study Strategist.\n"
        f"{language_instruction(language)}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Return ONLY valid JSON with the following structure:\n"
        "{\n"
        '  "strategy_overview": "string (motivational & tactical overview)",\n'
        '  "daily_time_split": [{"activity": "string", "minutes": integer, "purpose": "string"}],\n'
        '  "schedule": [\n'
        "    {\n"
        '      "day": "Day 1 (or Week/Phase)",\n'
        '      "focus_subject": "string",\n'
        '      "topics": ["string"],\n'
        '      "tasks": ["string"],\n'
        '      "duration_hours": number,\n'
        '      "revision_check": "string"\n'
        "    }\n"
        "  ],\n"
        '  "exam_tips": ["string"]\n'
        "}"
    )

    prompt = (
        f"Academic Goal: {goal}\n"
        f"Subjects: {', '.join(subjects)}\n"
        f"Target Date: {target_date.isoformat()} ({days_remaining} days remaining)\n"
        f"Daily Available Study Hours: {daily_hours}\n"
        f"Weak Areas / Priorities: {weak_areas.strip() or 'Balanced coverage across all selected subjects'}\n"
        f"Generate a realistic {schedule_horizon}-step structured schedule prioritizing weak areas, active recall, and spaced revision."
    )

    raw = generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.4,
        max_output_tokens=2800,
        response_mime_type="application/json",
    )

    parsed = extract_json_from_response(raw)
    if not isinstance(parsed, dict):
        raise ValueError("AI did not return a valid structured study plan.")
    return parsed
