"""SQLite persistence layer for EduGenius AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Manages SQLite storage for documents, chats, quizzes, notes, flashcards, plans, and settings."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    original_name TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    subject TEXT DEFAULT 'General Knowledge',
                    summary TEXT DEFAULT '',
                    important_questions_json TEXT DEFAULT '[]',
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    module TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    language TEXT DEFAULT 'English',
                    difficulty TEXT DEFAULT 'Intermediate',
                    subject TEXT DEFAULT 'General Knowledge',
                    document_id INTEGER NULL,
                    sources_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS quiz_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    quiz_title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    document_id INTEGER NULL,
                    subject TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    language TEXT NOT NULL,
                    total_questions INTEGER NOT NULL,
                    correct_answers REAL NOT NULL,
                    score_percentage REAL NOT NULL,
                    topic_breakdown_json TEXT NOT NULL,
                    weak_topics_json TEXT NOT NULL,
                    questions_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS notes_library (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    language TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    content_markdown TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS flashcard_decks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    language TEXT NOT NULL,
                    cards_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS study_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal TEXT NOT NULL,
                    subjects_json TEXT NOT NULL,
                    exam_date TEXT NOT NULL,
                    daily_hours REAL NOT NULL,
                    difficulty TEXT NOT NULL,
                    language TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def add_document(
        self,
        filename: str,
        original_name: str,
        file_size_bytes: int,
        page_count: int,
        chunk_count: int,
        subject: str = "General Knowledge",
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (
                    filename, original_name, file_size_bytes, page_count,
                    chunk_count, subject, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (filename, original_name, file_size_bytes, page_count, chunk_count, subject, _utc_now()),
            )
            return int(cur.lastrowid)

    def get_document(self, doc_id: int) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return self._parse_document_row(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
            return [self._parse_document_row(r) for r in rows]

    def update_document_summary(self, doc_id: int, summary: str) -> None:
        with self._connection() as conn:
            conn.execute("UPDATE documents SET summary = ? WHERE id = ?", (summary, doc_id))

    def update_document_questions(self, doc_id: int, questions: list[dict[str, Any]]) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE documents SET important_questions_json = ? WHERE id = ?",
                (json.dumps(questions, ensure_ascii=False), doc_id),
            )

    def delete_document(self, doc_id: int) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    @staticmethod
    def _parse_document_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        try:
            item["important_questions"] = json.loads(item.get("important_questions_json") or "[]")
        except json.JSONDecodeError:
            item["important_questions"] = []
        return item

    # ------------------------------------------------------------------
    # Chat Messages
    # ------------------------------------------------------------------
    def add_chat_message(
        self,
        session_id: str,
        module: str,
        role: str,
        content: str,
        language: str = "English",
        difficulty: str = "Intermediate",
        subject: str = "General Knowledge",
        document_id: int | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, module, role, content, language,
                    difficulty, subject, document_id, sources_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    module,
                    role,
                    content,
                    language,
                    difficulty,
                    subject,
                    document_id,
                    json.dumps(sources or [], ensure_ascii=False),
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def get_chat_messages(
        self,
        session_id: str | None = None,
        module: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM chat_messages WHERE 1=1"
        params: list[Any] = []
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        if module:
            query += " AND module = ?"
            params.append(module)
        query += " ORDER BY id ASC LIMIT ?"
        params.append(limit)

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["sources"] = json.loads(item.get("sources_json") or "[]")
                except json.JSONDecodeError:
                    item["sources"] = []
                results.append(item)
            return results

    def list_chat_sessions(self, module: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT
                session_id,
                module,
                MAX(subject) AS subject,
                MAX(language) AS language,
                COUNT(*) AS message_count,
                MIN(created_at) AS started_at,
                MAX(created_at) AS last_activity,
                (
                    SELECT cm2.content
                    FROM chat_messages cm2
                    WHERE cm2.session_id = cm.session_id AND cm2.role = 'user'
                    ORDER BY cm2.id ASC LIMIT 1
                ) AS first_question
            FROM chat_messages cm
        """
        params: list[Any] = []
        if module:
            query += " WHERE module = ?"
            params.append(module)
        query += " GROUP BY session_id, module ORDER BY MAX(id) DESC"

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def delete_chat_session(self, session_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))

    def clear_all_chats(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM chat_messages")

    # ------------------------------------------------------------------
    # Quiz Results
    # ------------------------------------------------------------------
    def add_quiz_result(
        self,
        quiz_title: str,
        source_type: str,
        subject: str,
        topic: str,
        difficulty: str,
        language: str,
        total_questions: int,
        correct_answers: float,
        score_percentage: float,
        topic_breakdown: dict[str, Any],
        weak_topics: list[str],
        questions: list[dict[str, Any]],
        document_id: int | None = None,
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO quiz_results (
                    quiz_title, source_type, document_id, subject, topic,
                    difficulty, language, total_questions, correct_answers,
                    score_percentage, topic_breakdown_json, weak_topics_json,
                    questions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    quiz_title,
                    source_type,
                    document_id,
                    subject,
                    topic,
                    difficulty,
                    language,
                    total_questions,
                    correct_answers,
                    score_percentage,
                    json.dumps(topic_breakdown, ensure_ascii=False),
                    json.dumps(weak_topics, ensure_ascii=False),
                    json.dumps(questions, ensure_ascii=False),
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_quiz_results(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM quiz_results ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["topic_breakdown"] = json.loads(item.get("topic_breakdown_json") or "{}")
                item["weak_topics"] = json.loads(item.get("weak_topics_json") or "[]")
                item["questions"] = json.loads(item.get("questions_json") or "[]")
                results.append(item)
            return results

    # ------------------------------------------------------------------
    # Notes, Flashcards, Study Plans
    # ------------------------------------------------------------------
    def add_note(
        self, title: str, subject: str, topic: str, language: str, difficulty: str, content_markdown: str
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO notes_library (title, subject, topic, language, difficulty, content_markdown, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (title, subject, topic, language, difficulty, content_markdown, _utc_now()),
            )
            return int(cur.lastrowid)

    def list_notes(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM notes_library ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def delete_note(self, note_id: int) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM notes_library WHERE id = ?", (note_id,))

    def add_flashcard_deck(
        self, title: str, subject: str, topic: str, language: str, cards: list[dict[str, Any]]
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO flashcard_decks (title, subject, topic, language, cards_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title, subject, topic, language, json.dumps(cards, ensure_ascii=False), _utc_now()),
            )
            return int(cur.lastrowid)

    def list_flashcard_decks(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM flashcard_decks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            decks: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["cards"] = json.loads(item.get("cards_json") or "[]")
                decks.append(item)
            return decks

    def delete_flashcard_deck(self, deck_id: int) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM flashcard_decks WHERE id = ?", (deck_id,))

    def add_study_plan(
        self,
        goal: str,
        subjects: list[str],
        exam_date: str,
        daily_hours: float,
        difficulty: str,
        language: str,
        plan: dict[str, Any],
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO study_plans (goal, subjects_json, exam_date, daily_hours, difficulty, language, plan_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    goal,
                    json.dumps(subjects, ensure_ascii=False),
                    exam_date,
                    daily_hours,
                    difficulty,
                    language,
                    json.dumps(plan, ensure_ascii=False),
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_study_plans(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM study_plans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            plans: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["subjects"] = json.loads(item.get("subjects_json") or "[]")
                item["plan"] = json.loads(item.get("plan_json") or "{}")
                plans.append(item)
            return plans

    def delete_study_plan(self, plan_id: int) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM study_plans WHERE id = ?", (plan_id,))

    # ------------------------------------------------------------------
    # Settings & Analytics
    # ------------------------------------------------------------------
    def set_setting(self, key: str, value: str) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO user_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, _utc_now()),
            )

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connection() as conn:
            row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def get_dashboard_stats(self) -> dict[str, Any]:
        with self._connection() as conn:
            docs_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chats_count = conn.execute(
                "SELECT COUNT(*) FROM chat_messages WHERE role = 'user'"
            ).fetchone()[0]
            quizzes_count = conn.execute("SELECT COUNT(*) FROM quiz_results").fetchone()[0]
            avg_score = conn.execute(
                "SELECT COALESCE(AVG(score_percentage), 0) FROM quiz_results"
            ).fetchone()[0]
            notes_count = conn.execute("SELECT COUNT(*) FROM notes_library").fetchone()[0]
            decks_count = conn.execute("SELECT COUNT(*) FROM flashcard_decks").fetchone()[0]
            plans_count = conn.execute("SELECT COUNT(*) FROM study_plans").fetchone()[0]

            return {
                "documents_count": int(docs_count),
                "questions_asked": int(chats_count),
                "quizzes_taken": int(quizzes_count),
                "average_score": round(float(avg_score), 1),
                "notes_count": int(notes_count),
                "flashcard_decks": int(decks_count),
                "study_plans": int(plans_count),
            }
