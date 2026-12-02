"""Automated unit and integration tests for EduGenius AI modules."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest

from bilingual import bilingual_chat, generate_bilingual_notes, translate_technical_concept
from chatbot import ask_tutor, get_subject_starter_prompts
from config import AVAILABLE_MODELS, SUBJECT_CATEGORIES, get_api_key
from database import DatabaseManager
from flashcards import generate_flashcards
from notes_generator import generate_smart_notes
from pdf_processor import PDFProcessingError, chunk_pages, extract_text_from_pdf
from quiz_generator import evaluate_quiz, generate_quiz
from rag_pipeline import RAGPipeline
from study_planner import generate_study_plan
from utils import (
    ValidationError,
    extract_json_from_response,
    format_gemini_error,
    sanitize_filename,
    validate_non_empty,
    validate_pdf_bytes,
)


def _create_sample_pdf_bytes(pages_text: list[str], password: str | None = None) -> bytes:
    """Create a real PDF in memory using PyMuPDF for testing."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    if password:
        enc = pymupdf.PDF_ENCRYPT_AES_256
        data = doc.tobytes(encryption=enc, user_pw=password, owner_pw=password)
    else:
        data = doc.tobytes()
    doc.close()
    return data


# ----------------------------------------------------------------------
# Utils & Validation Tests
# ----------------------------------------------------------------------
def test_validation_helpers():
    assert validate_non_empty("  Hello  ", "Query") == "Hello"
    with pytest.raises(ValidationError):
        validate_non_empty("   ", "Query")

    assert sanitize_filename("../../weird name?.pdf") == "weird_name_.pdf"

    with pytest.raises(ValidationError):
        validate_pdf_bytes(b"%PDF-1.4...", "notes.txt")
    with pytest.raises(ValidationError):
        validate_pdf_bytes(b"", "empty.pdf")
    with pytest.raises(ValidationError):
        validate_pdf_bytes(b"NOT_A_PDF", "bad.pdf")


def test_extract_json_and_error_formatting():
    raw = '```json\n{"found_in_document": true, "answer": "Photosynthesis occurs in chloroplasts.", "cited_pages": [1]}\n```'
    parsed = extract_json_from_response(raw)
    assert parsed["found_in_document"] is True
    assert parsed["cited_pages"] == [1]

    assert "API key" in format_gemini_error(RuntimeError("401 API_KEY_INVALID"))
    assert "quota" in format_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert "unavailable" in format_gemini_error(RuntimeError("404 model not found"))


# ----------------------------------------------------------------------
# PDF Processor & RAG Pipeline Tests
# ----------------------------------------------------------------------
def test_pdf_extraction_chunking_and_errors():
    pdf_bytes = _create_sample_pdf_bytes(
        [
            "Page one covers Photosynthesis. Chlorophyll absorbs sunlight in chloroplasts to convert CO2 and water into glucose.",
            "Page two covers Newton's Second Law. Force equals mass multiplied by acceleration (F = m * a).",
        ]
    )
    pages, meta = extract_text_from_pdf(pdf_bytes, "science_notes.pdf")
    assert meta["page_count"] == 2
    assert len(pages) == 2
    assert "Photosynthesis" in pages[0].text

    chunks = chunk_pages(pages, chunk_size=120, overlap=20)
    assert len(chunks) >= 2
    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 2 for c in chunks)

    # Corrupted PDF
    with pytest.raises(PDFProcessingError):
        extract_text_from_pdf(b"%PDF-1.4\ncorrupted_binary_stream", "broken.pdf")

    # Password-protected PDF
    locked_pdf = _create_sample_pdf_bytes(["Secret study material"], password="secret123")
    with pytest.raises(PDFProcessingError, match="password-protected"):
        extract_text_from_pdf(locked_pdf, "locked.pdf")


def test_rag_indexing_retrieval_and_grounded_qa(tmp_path: Path):
    pdf_bytes = _create_sample_pdf_bytes(
        [
            "Mitochondria are known as the powerhouse of the cell because they generate ATP through cellular respiration.",
            "Binary Search has O(log n) time complexity on sorted arrays by halving the search interval each step.",
        ]
    )
    pages, _ = extract_text_from_pdf(pdf_bytes, "biology_cs.pdf")
    chunks = chunk_pages(pages, chunk_size=400, overlap=50)

    rag = RAGPipeline(vector_store_dir=tmp_path / "vs")
    # Force deterministic offline TF-IDF fallback in unit tests so tests never stall downloading HF weights
    rag.embedder._st_failed = True
    count = rag.index_document(doc_id=101, chunks=chunks)
    assert count == len(chunks)

    hits = rag.retrieve(101, "What is the time complexity of Binary Search?", top_k=2)
    assert hits
    assert hits[0].page_number == 2
    assert "O(log n)" in hits[0].text

    # Test grounded answer
    mock_found = json.dumps(
        {
            "found_in_document": True,
            "answer": "Binary Search has O(log n) time complexity on sorted arrays [Page 2].",
            "cited_pages": [2],
        }
    )
    with patch("rag_pipeline.generate_ai_response", return_value=mock_found):
        ans = rag.answer_question(101, "Time complexity of Binary Search?", api_key="test_key")
        assert ans.found_in_document is True
        assert 2 in ans.cited_pages
        assert "O(log n)" in ans.answer

    # Test missing info refusal
    mock_missing = json.dumps(
        {
            "found_in_document": False,
            "answer": "This information is not available in the uploaded document.",
            "cited_pages": [],
        }
    )
    with patch("rag_pipeline.generate_ai_response", return_value=mock_missing):
        ans_missing = rag.answer_question(101, "Who won the 2022 FIFA World Cup?", api_key="test_key")
        assert ans_missing.found_in_document is False
        assert ans_missing.cited_pages == []


# ----------------------------------------------------------------------
# Database Tests
# ----------------------------------------------------------------------
def test_database_crud_and_analytics(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test_edu.db")
    doc_id = db.add_document("stored.pdf", "Physics.pdf", 2048, 12, 30, "Physics")
    assert db.get_document(doc_id)["original_name"] == "Physics.pdf"

    db.update_document_summary(doc_id, "Complete summary text")
    assert db.get_document(doc_id)["summary"] == "Complete summary text"

    db.add_chat_message("sess1", "chatbot", "user", "Explain gravity", subject="Physics")
    db.add_chat_message("sess1", "chatbot", "assistant", "Gravity attracts mass.", subject="Physics")
    sessions = db.list_chat_sessions(module="chatbot")
    assert len(sessions) == 1
    assert sessions[0]["message_count"] == 2

    db.add_quiz_result(
        quiz_title="Physics Quiz",
        source_type="topic",
        subject="Physics",
        topic="Gravity",
        difficulty="Beginner",
        language="English",
        total_questions=4,
        correct_answers=3.0,
        score_percentage=75.0,
        topic_breakdown={"Gravity": {"earned": 3, "possible": 4, "percentage": 75.0}},
        weak_topics=[],
        questions=[],
    )
    stats = db.get_dashboard_stats()
    assert stats["documents_count"] == 1
    assert stats["questions_asked"] == 1
    assert stats["quizzes_taken"] == 1
    assert stats["average_score"] == 75.0

    db.set_setting("theme_mode", "Dark")
    assert db.get_setting("theme_mode") == "Dark"


# ----------------------------------------------------------------------
# Quiz Generator & Evaluation Tests
# ----------------------------------------------------------------------
def test_quiz_generation_and_evaluation():
    sample_quiz = json.dumps(
        [
            {
                "id": 1,
                "type": "MCQ",
                "topic": "Kinematics",
                "question": "What is the SI unit of acceleration?",
                "options": ["m/s", "m/s^2", "N", "J"],
                "correct_answer": "m/s^2",
                "explanation": "Acceleration is change in velocity per second.",
                "page_reference": None,
            },
            {
                "id": 2,
                "type": "True/False",
                "topic": "Optics",
                "question": "Light travels faster in glass than in vacuum.",
                "options": ["True", "False"],
                "correct_answer": "False",
                "explanation": "Light has maximum speed in vacuum.",
                "page_reference": None,
            },
            {
                "id": 3,
                "type": "Short Answer",
                "topic": "Thermodynamics",
                "question": "State the first law of thermodynamics.",
                "options": [],
                "correct_answer": "Energy cannot be created or destroyed, only conserved and transformed.",
                "explanation": "Law of conservation of energy.",
                "page_reference": None,
            },
        ]
    )
    with patch("quiz_generator.generate_ai_response", return_value=sample_quiz):
        qs = generate_quiz(subject="Physics", topic="General Physics", num_questions=3)
        assert len(qs) == 3

    # Evaluate with 1 right MCQ, 1 wrong T/F, 1 short answer (fallback grader)
    eval_res = evaluate_quiz(
        qs,
        {
            1: "m/s^2",
            2: "True",
            3: "Energy is conserved and cannot be created or destroyed.",
        },
    )
    assert eval_res["total_questions"] == 3
    assert eval_res["correct_answers"] == 2.0
    assert eval_res["score_percentage"] == 66.7
    assert "Optics" in eval_res["weak_topics"]


# ----------------------------------------------------------------------
# Chatbot, Bilingual, Notes, Flashcards, Planner Tests
# ----------------------------------------------------------------------
def test_supporting_ai_modules():
    assert "Mathematics" in SUBJECT_CATEGORIES
    assert "Tamil" in SUBJECT_CATEGORIES
    assert len(AVAILABLE_MODELS) >= 3
    assert get_api_key("AIzaTest123") == "AIzaTest123"
    assert len(get_subject_starter_prompts("Computer Science")) == 3

    with patch("chatbot.generate_ai_response", return_value="Step-by-step explanation"):
        out = ask_tutor("What is recursion?", doubt_solver_mode=True, language="Tamil")
        assert "Step-by-step" in out

    with patch("bilingual.generate_ai_response", return_value="ஒளிச்சேர்க்கை விளக்கம்"):
        bi_out = bilingual_chat("Explain Photosynthesis", response_language="Tamil")
        assert "ஒளிச்சேர்க்கை" in bi_out
        tr_out = translate_technical_concept("Photosynthesis", direction="English → Tamil")
        assert tr_out
        bn_out = generate_bilingual_notes("Photosynthesis")
        assert bn_out

    with patch("notes_generator.generate_ai_response", return_value="# Notes\n- Point 1"):
        notes = generate_smart_notes(subject="Biology", topic="Cell Division")
        assert "# Notes" in notes

    fc_json = json.dumps([{"front": "What is ATP?", "back": "Cellular energy currency", "hint": "Energy", "category": "Bio"}])
    with patch("flashcards.generate_ai_response", return_value=fc_json):
        cards = generate_flashcards(subject="Biology", topic="Cells", count=1)
        assert len(cards) == 1
        assert cards[0]["front"] == "What is ATP?"

    plan_json = json.dumps(
        {
            "strategy_overview": "Focus on fundamentals first.",
            "daily_time_split": [{"activity": "Study", "minutes": 90, "purpose": "Core"}],
            "schedule": [
                {
                    "day": "Day 1",
                    "focus_subject": "Mathematics",
                    "topics": ["Calculus"],
                    "tasks": ["Solve 10 problems"],
                    "duration_hours": 2.0,
                    "revision_check": "Quick quiz",
                }
            ],
            "exam_tips": ["Revise daily"],
        }
    )
    with patch("study_planner.generate_ai_response", return_value=plan_json):
        plan = generate_study_plan(
            goal="Midterm",
            subjects=["Mathematics"],
            target_date=date.today() + timedelta(days=7),
            daily_hours=2.0,
        )
        assert plan["schedule"][0]["focus_subject"] == "Mathematics"
