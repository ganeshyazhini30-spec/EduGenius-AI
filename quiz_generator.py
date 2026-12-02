"""Smart AI Quiz Generator and Evaluation Engine (Topic-based & PDF-based)."""

from __future__ import annotations

import re
from typing import Any

from config import difficulty_instruction, generate_ai_response, language_instruction
from utils import extract_json_from_response


def generate_quiz(
    *,
    subject: str,
    topic: str,
    num_questions: int = 5,
    question_types: list[str] | None = None,
    difficulty: str = "Intermediate",
    language: str = "English",
    pdf_context: str = "",
    api_key: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """
    Generate structured quiz questions (MCQ, True/False, Short Answer) from a topic or PDF excerpt.
    """
    selected_types = question_types or ["MCQ", "True/False", "Short Answer"]
    types_str = ", ".join(selected_types)

    system_prompt = (
        "You are EduGenius AI's Smart Assessment Engine.\n"
        f"{language_instruction(language)}\n"
        f"{difficulty_instruction(difficulty)}\n"
        "Generate an accurate, unambiguous educational quiz.\n"
        "Return ONLY a JSON array of question objects. Each object MUST have:\n"
        "- `id`: integer (1..N)\n"
        "- `type`: exactly one of 'MCQ', 'True/False', 'Short Answer'\n"
        "- `topic`: string (specific subtopic tested by this question)\n"
        "- `question`: string\n"
        "- `options`: array of 4 strings for 'MCQ', ['True', 'False'] for 'True/False', or [] for 'Short Answer'\n"
        "- `correct_answer`: string (must match one option verbatim for MCQ/True/False, or concise model answer for Short Answer)\n"
        "- `explanation`: string (clear explanation of why the answer is correct)\n"
        "- `page_reference`: integer or null (PDF page number if generated from PDF, else null)"
    )

    if pdf_context.strip():
        prompt = (
            f"Subject: {subject}\n"
            f"Number of Questions: {num_questions}\n"
            f"Allowed Question Types (distribute cleanly): {types_str}\n"
            "Generate all questions strictly from the following PDF study material and include `page_reference`:\n\n"
            f"{pdf_context}"
        )
    else:
        prompt = (
            f"Subject: {subject}\n"
            f"Topic: {topic}\n"
            f"Number of Questions: {num_questions}\n"
            f"Allowed Question Types (distribute cleanly): {types_str}\n"
            "Generate the quiz now."
        )

    raw = generate_ai_response(
        prompt,
        system_instruction=system_prompt,
        model=model,
        api_key=api_key,
        temperature=0.35,
        max_output_tokens=3000,
        response_mime_type="application/json",
    )

    data = extract_json_from_response(raw)
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if not isinstance(data, list) or not data:
        raise ValueError("AI could not generate valid quiz questions. Please try again.")

    normalized: list[dict[str, Any]] = []
    for idx, q in enumerate(data[:num_questions], start=1):
        q_type = str(q.get("type", "MCQ")).strip()
        if q_type not in {"MCQ", "True/False", "Short Answer"}:
            q_type = "MCQ" if q.get("options") else "Short Answer"

        options = q.get("options") or []
        if q_type == "True/False" and not options:
            options = ["True", "False"]

        normalized.append(
            {
                "id": idx,
                "type": q_type,
                "topic": str(q.get("topic") or topic or subject).strip(),
                "question": str(q.get("question") or "").strip(),
                "options": [str(opt).strip() for opt in options],
                "correct_answer": str(q.get("correct_answer") or "").strip(),
                "explanation": str(q.get("explanation") or "").strip(),
                "page_reference": q.get("page_reference"),
            }
        )
    return normalized


def _heuristic_short_answer_score(user_answer: str, expected_answer: str) -> tuple[float, str]:
    """Deterministic fallback grader using token overlap when Gemini grading is unavailable."""
    u_tokens = set(re.findall(r"[\w\u0B80-\u0BFF]{2,}", user_answer.lower()))
    e_tokens = set(re.findall(r"[\w\u0B80-\u0BFF]{2,}", expected_answer.lower()))
    if not u_tokens or not e_tokens:
        return 0.0, "No matching answer provided."
    overlap = len(u_tokens & e_tokens) / max(1, len(e_tokens))
    if overlap >= 0.55:
        return 1.0, "Good match with key concepts."
    if overlap >= 0.25:
        return 0.5, "Partially correct; compare with the full model answer."
    return 0.0, "Key concepts from the expected answer were missing."


def _evaluate_short_answers_batch(
    short_items: list[dict[str, Any]],
    *,
    language: str,
    api_key: str | None,
    model: str | None,
) -> dict[int, tuple[float, str]]:
    """Grade all short-answer responses in a single Gemini call with deterministic fallback."""
    if not short_items:
        return {}

    payload = [
        {
            "id": item["id"],
            "question": item["question"],
            "expected_answer": item["correct_answer"],
            "student_answer": item["user_answer"],
        }
        for item in short_items
    ]

    try:
        sys_prompt = (
            "You are a fair academic grader.\n"
            f"{language_instruction(language)}\n"
            "Grade each student short answer against the expected answer. "
            "Return a JSON array of objects with keys: `id` (integer), `score` (0.0, 0.5, or 1.0), `feedback` (brief 1-sentence comment)."
        )
        raw = generate_ai_response(
            f"Grade these responses:\n{payload}",
            system_instruction=sys_prompt,
            model=model,
            api_key=api_key,
            temperature=0.1,
            max_output_tokens=1200,
            response_mime_type="application/json",
        )
        parsed = extract_json_from_response(raw)
        if isinstance(parsed, dict) and "results" in parsed:
            parsed = parsed["results"]
        grades: dict[int, tuple[float, str]] = {}
        if isinstance(parsed, list):
            for entry in parsed:
                qid = int(entry["id"])
                score = float(entry.get("score", 0.0))
                score = min(1.0, max(0.0, score))
                grades[qid] = (score, str(entry.get("feedback") or "").strip())
            if grades:
                return grades
    except Exception:
        pass

    # Fallback deterministic scoring
    return {
        item["id"]: _heuristic_short_answer_score(item["user_answer"], item["correct_answer"])
        for item in short_items
    }


def evaluate_quiz(
    questions: list[dict[str, Any]],
    user_answers: dict[int, str],
    *,
    language: str = "English",
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate all quiz responses, compute score & percentage, build topic breakdown, and recommend revision topics.
    """
    short_to_grade: list[dict[str, Any]] = []
    for q in questions:
        qid = q["id"]
        u_ans = (user_answers.get(qid) or "").strip()
        if q["type"] == "Short Answer" and u_ans:
            short_to_grade.append(
                {
                    "id": qid,
                    "question": q["question"],
                    "correct_answer": q["correct_answer"],
                    "user_answer": u_ans,
                }
            )

    short_grades = _evaluate_short_answers_batch(
        short_to_grade, language=language, api_key=api_key, model=model
    )

    evaluated_questions: list[dict[str, Any]] = []
    topic_stats: dict[str, dict[str, float]] = {}
    total_earned = 0.0

    for q in questions:
        qid = q["id"]
        q_type = q["type"]
        topic = q.get("topic") or "General"
        u_ans = (user_answers.get(qid) or "").strip()
        expected = (q.get("correct_answer") or "").strip()

        if q_type in {"MCQ", "True/False"}:
            is_correct = u_ans.lower() == expected.lower() and bool(u_ans)
            points = 1.0 if is_correct else 0.0
            grader_feedback = (
                "Correct!" if is_correct else f"Expected answer: {expected}"
            )
        else:
            if not u_ans:
                points = 0.0
                grader_feedback = "No answer submitted."
            else:
                points, grader_feedback = short_grades.get(
                    qid, _heuristic_short_answer_score(u_ans, expected)
                )
            is_correct = points >= 0.75

        total_earned += points
        if topic not in topic_stats:
            topic_stats[topic] = {"earned": 0.0, "possible": 0.0}
        topic_stats[topic]["earned"] += points
        topic_stats[topic]["possible"] += 1.0

        evaluated_questions.append(
            {
                **q,
                "user_answer": u_ans,
                "points_earned": points,
                "is_correct": is_correct,
                "grader_feedback": grader_feedback,
            }
        )

    total_questions = len(questions)
    percentage = round((total_earned / total_questions) * 100, 1) if total_questions else 0.0

    topic_breakdown: dict[str, dict[str, Any]] = {}
    weak_topics: list[str] = []
    for t_name, stats in topic_stats.items():
        pct = round((stats["earned"] / stats["possible"]) * 100, 1) if stats["possible"] else 0.0
        topic_breakdown[t_name] = {
            "earned": stats["earned"],
            "possible": stats["possible"],
            "percentage": pct,
        }
        if pct < 70.0:
            weak_topics.append(t_name)

    return {
        "total_questions": total_questions,
        "correct_answers": round(total_earned, 2),
        "score_percentage": percentage,
        "topic_breakdown": topic_breakdown,
        "weak_topics": weak_topics,
        "evaluated_questions": evaluated_questions,
    }
