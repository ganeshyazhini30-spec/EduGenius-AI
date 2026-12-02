"""EduGenius AI – Smart Bilingual Learning Assistant (Main Streamlit Application)."""

from __future__ import annotations

import json
import random
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from bilingual import bilingual_chat, generate_bilingual_notes, translate_technical_concept
from chatbot import ask_tutor, get_subject_starter_prompts
from config import (
    APP_SUBTITLE,
    APP_TITLE,
    ASSETS_DIR,
    AVAILABLE_MODELS,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATABASE_PATH,
    DEFAULT_GEMINI_MODEL,
    DIFFICULTY_LEVELS,
    SUBJECT_CATEGORIES,
    SUPPORTED_LANGUAGES,
    UPLOAD_DIR,
    get_api_key,
    list_live_gemini_models,
    test_api_connection,
)
from database import DatabaseManager
from flashcards import generate_flashcards
from notes_generator import generate_smart_notes
from pdf_processor import PDFProcessingError, chunk_pages, extract_text_from_pdf
from quiz_generator import evaluate_quiz, generate_quiz
from rag_pipeline import RAGPipeline
from study_planner import generate_study_plan
from utils import (
    ValidationError,
    format_timestamp,
    sanitize_filename,
    text_to_speech_bytes,
    truncate_text,
    validate_non_empty,
)

NAV_PAGES = [
    "Home Dashboard",
    "AI Learning Chatbot",
    "PDF Question Answering",
    "Bilingual Learning",
    "Smart Quiz Generator",
    "AI Notes Generator",
    "Flashcards",
    "Study Planner",
    "Learning Progress",
    "Chat History",
    "Settings",
]

NAV_ICONS = {
    "Home Dashboard": "🏠",
    "AI Learning Chatbot": "💬",
    "PDF Question Answering": "📄",
    "Bilingual Learning": "🌐",
    "Smart Quiz Generator": "📝",
    "AI Notes Generator": "📒",
    "Flashcards": "🗂️",
    "Study Planner": "📅",
    "Learning Progress": "📊",
    "Chat History": "🕘",
    "Settings": "⚙️",
}


# ----------------------------------------------------------------------
# Cached Singletons & State Initialization
# ----------------------------------------------------------------------
@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager(DATABASE_PATH)


@st.cache_resource
def get_rag() -> RAGPipeline:
    return RAGPipeline()


def _init_session_state(db: DatabaseManager) -> None:
    defaults: dict[str, Any] = {
        "nav_radio": "Home Dashboard",
        "theme_mode": db.get_setting("theme_mode", "Light"),
        "language": db.get_setting("default_language", "English"),
        "difficulty": db.get_setting("default_difficulty", "Intermediate"),
        "gemini_model": db.get_setting("gemini_model", DEFAULT_GEMINI_MODEL),
        "custom_api_key": "",
        "live_models": AVAILABLE_MODELS,
        "chatbot_session_id": f"chat_{uuid.uuid4().hex[:10]}",
        "pdf_session_id": f"pdf_{uuid.uuid4().hex[:10]}",
        "bilingual_session_id": f"bi_{uuid.uuid4().hex[:10]}",
        "selected_subject": "Computer Science",
        "active_doc_id": None,
        "quiz_state": None,
        "quiz_evaluation": None,
        "active_flashcards": [],
        "fc_index": 0,
        "fc_flipped": False,
        "fc_title": "",
        "active_study_plan": None,
        "tts_cache": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _navigate_to(page: str) -> None:
    if page in NAV_PAGES:
        st.session_state["nav_radio"] = page


def _active_api_key() -> str:
    return get_api_key(st.session_state.get("custom_api_key", ""))


def _active_model() -> str:
    return st.session_state.get("gemini_model") or DEFAULT_GEMINI_MODEL


# ----------------------------------------------------------------------
# Styling & Theme Injection
# ----------------------------------------------------------------------
def _inject_styles() -> None:
    css_path = ASSETS_DIR / "styles.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    is_dark = st.session_state.get("theme_mode", "Light") == "Dark"
    if is_dark:
        theme_vars = """
        :root {
            --eg-card-bg: #1E293B;
            --eg-surface: #0F172A;
            --eg-border: #334155;
            --eg-text: #F1F5F9;
            --eg-muted: #94A3B8;
        }
        .stApp {
            background-color: #0B1120;
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1E293B;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown li, label, .stSelectbox label, .stTextInput label {
            color: #E2E8F0;
        }
        """
    else:
        theme_vars = """
        :root {
            --eg-card-bg: #FFFFFF;
            --eg-surface: #F8FAFC;
            --eg-border: #E2E8F0;
            --eg-text: #0F172A;
            --eg-muted: #475569;
        }
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        """

    st.markdown(f"<style>{theme_vars}\n{base_css}</style>", unsafe_allow_html=True)


def _render_section_header(icon: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="eg-section-header">
            <span style="font-size:1.7rem;">{icon}</span>
            <h2 class="eg-section-title">{title}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)


def _render_tts_button(text: str, language: str, key_suffix: str) -> None:
    """Render an on-demand Listen (Text-to-Speech) button and audio player."""
    cache = st.session_state["tts_cache"]
    col1, col2 = st.columns([1.2, 4])
    with col1:
        if st.button("🔊 Listen", key=f"tts_btn_{key_suffix}"):
            with st.spinner("Generating audio..."):
                audio_bytes, err = text_to_speech_bytes(text, language=language)
            if err:
                st.warning(err)
            elif audio_bytes:
                cache[key_suffix] = audio_bytes
    with col2:
        if key_suffix in cache:
            st.audio(cache[key_suffix], format="audio/mp3")


def _subject_picker(key_prefix: str, default_subject: str | None = None) -> str:
    """Render subject dropdown with Custom Subject support."""
    idx = (
        SUBJECT_CATEGORIES.index(default_subject)
        if default_subject in SUBJECT_CATEGORIES
        else 0
    )
    chosen = st.selectbox("Subject", SUBJECT_CATEGORIES, index=idx, key=f"{key_prefix}_subj")
    if chosen == "Custom Subject":
        custom = st.text_input(
            "Enter Custom Subject",
            placeholder="e.g., Quantum Mechanics, Data Science, Economics",
            key=f"{key_prefix}_custom_subj",
        )
        return custom.strip() or "General Knowledge"
    return chosen


def _require_api_key_banner() -> bool:
    if _active_api_key():
        return True
    st.warning(
        "Gemini API key is not configured yet. Go to **Settings** in the sidebar to add your "
        "API key (or set `GEMINI_API_KEY` in `.env`) to enable AI generation."
    )
    return False


# ----------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------
def _render_sidebar(db: DatabaseManager) -> str:
    with st.sidebar:
        logo_file = ASSETS_DIR / "logo.png"
        col_logo, col_title = st.columns([1, 2.8])
        with col_logo:
            if logo_file.exists():
                st.image(str(logo_file), width=52)
        with col_title:
            st.markdown(
                f"<div style='font-size:1.25rem;font-weight:800;line-height:1.15;'>{APP_TITLE}</div>"
                f"<div style='font-size:0.76rem;opacity:0.75;'>{APP_SUBTITLE}</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div class='eg-sidebar-brand'></div>", unsafe_allow_html=True)

        selected = st.radio(
            "Navigation",
            NAV_PAGES,
            format_func=lambda name: f"{NAV_ICONS.get(name, '')}  {name}",
            key="nav_radio",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Quick Preferences**")

        st.session_state["language"] = st.selectbox(
            "Language",
            SUPPORTED_LANGUAGES,
            index=SUPPORTED_LANGUAGES.index(st.session_state["language"])
            if st.session_state["language"] in SUPPORTED_LANGUAGES
            else 0,
            key="sidebar_lang",
        )
        st.session_state["difficulty"] = st.selectbox(
            "Learning Level",
            DIFFICULTY_LEVELS,
            index=DIFFICULTY_LEVELS.index(st.session_state["difficulty"])
            if st.session_state["difficulty"] in DIFFICULTY_LEVELS
            else 1,
            key="sidebar_diff",
        )
        theme_choice = st.radio(
            "Theme",
            ["Light", "Dark"],
            horizontal=True,
            index=0 if st.session_state["theme_mode"] == "Light" else 1,
            key="sidebar_theme",
        )
        if theme_choice != st.session_state["theme_mode"]:
            st.session_state["theme_mode"] = theme_choice
            db.set_setting("theme_mode", theme_choice)
            st.rerun()

        st.divider()
        if _active_api_key():
            st.success(f"API Ready • `{_active_model()}`")
        else:
            st.error("API Key Missing")
            st.button("Open Settings", on_click=_navigate_to, args=("Settings",), use_container_width=True)

    return selected


# ----------------------------------------------------------------------
# 1. Home Dashboard
# ----------------------------------------------------------------------
def render_home_dashboard(db: DatabaseManager) -> None:
    st.markdown(
        """
        <div class="eg-hero">
            <div class="eg-hero-badge">BILINGUAL AI • RAG PDF TUTOR • SMART QUIZZES</div>
            <h1>EduGenius AI – Smart Learning Assistant</h1>
            <p>
                Master any academic subject in <strong>English &amp; Tamil (தமிழ்)</strong>.
                Upload textbooks to chat with page-cited answers, test yourself with adaptive AI quizzes,
                and track your progress across every module.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = db.get_dashboard_stats()
    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "PDFs Indexed", str(stats["documents_count"]), "#2563EB"),
        (k2, "Questions Asked", str(stats["questions_asked"]), "#7C3AED"),
        (k3, "Quizzes Completed", str(stats["quizzes_taken"]), "#06B6D4"),
        (k4, "Avg Quiz Score", f"{stats['average_score']}%", "#10B981"),
    ]
    for col, label, val, color in kpis:
        with col:
            st.markdown(
                f"""
                <div class="eg-stat-card" style="border-top-color:{color};">
                    <div class="eg-stat-label">{label}</div>
                    <div class="eg-stat-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Three Core Innovations")
    c1, c2, c3 = st.columns(3)
    innovations = [
        (
            c1,
            "📄",
            "AI PDF Question Answering (RAG)",
            "Upload textbooks or notes, index with FAISS embeddings, and get strictly grounded answers with exact page references.",
            "PDF Question Answering",
            "Open PDF Tutor",
        ),
        (
            c2,
            "🌐",
            "Bilingual Tutor (Tamil + English)",
            "Ask questions in English or Tamil, translate technical terms bidirectionally, and generate bilingual study notes.",
            "Bilingual Learning",
            "Open Bilingual Mode",
        ),
        (
            c3,
            "📝",
            "Smart AI Quiz Generator",
            "Create MCQs, True/False, and Short-Answer quizzes from topics or uploaded PDFs with analytics & revision tips.",
            "Smart Quiz Generator",
            "Start a Quiz",
        ),
    ]
    for col, icon, title, desc, target, btn_label in innovations:
        with col:
            st.markdown(
                f"""
                <div class="eg-card">
                    <div class="eg-card-icon">{icon}</div>
                    <div class="eg-card-title">{title}</div>
                    <p class="eg-card-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                btn_label,
                key=f"hero_go_{target}",
                type="primary",
                on_click=_navigate_to,
                args=(target,),
                use_container_width=True,
            )

    st.markdown("### Supporting Study Modules")
    m_cols = st.columns(3)
    supporting = [
        ("💬", "AI Chatbot & Doubt Solver", "Subject-wise tutoring with step-by-step doubt solving & TTS audio.", "AI Learning Chatbot"),
        ("📒", "Smart Notes Generator", "Condense long chapters into structured, exam-ready notes.", "AI Notes Generator"),
        ("🗂️", "AI Flashcards", "Active-recall Q&A decks from any topic or uploaded PDF.", "Flashcards"),
        ("📅", "AI Study Planner", "Personalized exam schedules tailored to your target date & hours.", "Study Planner"),
        ("📊", "Learning Progress", "Interactive Plotly charts of scores, topic mastery & weak areas.", "Learning Progress"),
        ("🕘", "Chat History", "Search, review, resume, or export past conversations anytime.", "Chat History"),
    ]
    for idx, (icon, title, desc, target) in enumerate(supporting):
        with m_cols[idx % 3]:
            st.markdown(
                f"""
                <div class="eg-card">
                    <div class="eg-card-title">{icon} {title}</div>
                    <p class="eg-card-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                f"Open {title.split()[0]}",
                key=f"supp_go_{target}",
                on_click=_navigate_to,
                args=(target,),
                use_container_width=True,
            )

    st.markdown("### Subject Learning Modules")
    st.caption("Pick a subject to jump directly into guided tutoring:")
    subj_cols = st.columns(4)
    for idx, subj in enumerate(SUBJECT_CATEGORIES[:-1]):
        with subj_cols[idx % 4]:
            if st.button(f"📘 {subj}", key=f"dash_subj_{subj}", use_container_width=True):
                st.session_state["selected_subject"] = subj
                _navigate_to("AI Learning Chatbot")
                st.rerun()


# ----------------------------------------------------------------------
# 2. AI Learning Chatbot (+ Doubt Solver + Subject Starters)
# ----------------------------------------------------------------------
def render_ai_chatbot(db: DatabaseManager) -> None:
    _render_section_header(
        "💬",
        "AI Learning Chatbot & Doubt Solver",
        "Ask academic questions, explore subject starter modules, or switch on Step-by-Step Doubt Solver mode.",
    )
    _require_api_key_banner()

    c1, c2, c3 = st.columns([2, 1.5, 1])
    with c1:
        subject = _subject_picker("chatbot", st.session_state.get("selected_subject"))
        st.session_state["selected_subject"] = subject
    with c2:
        doubt_mode = st.toggle(
            "🧩 Step-by-Step Doubt Solver",
            value=False,
            help="Structures every answer into Concept, Step-by-Step Solution, Example, Common Pitfall, and Practice Check.",
        )
    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("➕ New Session", use_container_width=True):
            st.session_state["chatbot_session_id"] = f"chat_{uuid.uuid4().hex[:10]}"
            st.rerun()

    session_id = st.session_state["chatbot_session_id"]
    history = db.get_chat_messages(session_id=session_id, module="chatbot")

    # Subject starter prompt chips
    with st.expander(f"✨ {subject} Starter Modules (Click to ask)", expanded=not history):
        starters = get_subject_starter_prompts(subject)
        s_cols = st.columns(len(starters))
        for i, starter in enumerate(starters):
            with s_cols[i]:
                if st.button(starter, key=f"starter_{i}", use_container_width=True):
                    st.session_state["pending_chatbot_prompt"] = starter

    for msg_idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_tts_button(msg["content"], msg.get("language", st.session_state["language"]), f"chat_{msg['id']}_{msg_idx}")

    typed_prompt = st.chat_input(
        f"Ask a {subject} question in {st.session_state['language']}..."
    )
    user_prompt = st.session_state.pop("pending_chatbot_prompt", None) or typed_prompt

    if user_prompt:
        try:
            cleaned_q = validate_non_empty(user_prompt, "Question")
        except ValidationError as exc:
            st.warning(str(exc))
            return

        with st.chat_message("user"):
            st.markdown(cleaned_q)

        db.add_chat_message(
            session_id=session_id,
            module="chatbot",
            role="user",
            content=cleaned_q,
            language=st.session_state["language"],
            difficulty=st.session_state["difficulty"],
            subject=subject,
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = ask_tutor(
                        cleaned_q,
                        history=history,
                        subject=subject,
                        language=st.session_state["language"],
                        difficulty=st.session_state["difficulty"],
                        doubt_solver_mode=doubt_mode,
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                    st.markdown(reply)
                    msg_id = db.add_chat_message(
                        session_id=session_id,
                        module="chatbot",
                        role="assistant",
                        content=reply,
                        language=st.session_state["language"],
                        difficulty=st.session_state["difficulty"],
                        subject=subject,
                    )
                    _render_tts_button(reply, st.session_state["language"], f"chat_{msg_id}_latest")
                except Exception as exc:
                    st.error(str(exc))


# ----------------------------------------------------------------------
# 3. PDF Question Answering (RAG)
# ----------------------------------------------------------------------
def render_pdf_qa(db: DatabaseManager, rag: RAGPipeline) -> None:
    _render_section_header(
        "📄",
        "AI-Powered PDF Question Answering (RAG)",
        "Upload textbooks, notes, or assignments. Answers are strictly grounded in your PDF with page references.",
    )
    _require_api_key_banner()

    # Upload Panel
    with st.expander("📤 Upload & Index a New PDF Document", expanded=not bool(db.list_documents())):
        up_col1, up_col2 = st.columns([2, 1])
        with up_col1:
            uploaded_file = st.file_uploader(
                "Choose a PDF study material (Max 50 MB)",
                type=["pdf"],
                key="pdf_uploader",
            )
        with up_col2:
            pdf_subject = _subject_picker("pdf_upload")

        if uploaded_file is not None and st.button("🚀 Process & Index PDF", type="primary"):
            file_bytes = uploaded_file.getvalue()
            with st.spinner("Extracting text, chunking pages, and building FAISS vector index..."):
                try:
                    pages, meta = extract_text_from_pdf(file_bytes, uploaded_file.name)
                    chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
                    safe_name = f"{uuid.uuid4().hex[:8]}_{sanitize_filename(uploaded_file.name)}"
                    save_path = UPLOAD_DIR / safe_name
                    save_path.write_bytes(file_bytes)

                    doc_id = db.add_document(
                        filename=safe_name,
                        original_name=uploaded_file.name,
                        file_size_bytes=len(file_bytes),
                        page_count=meta["page_count"],
                        chunk_count=len(chunks),
                        subject=pdf_subject,
                    )
                    rag.index_document(doc_id, chunks)
                    st.session_state["active_doc_id"] = doc_id
                    st.session_state["pdf_session_id"] = f"pdf_{doc_id}_{uuid.uuid4().hex[:6]}"
                    st.success(
                        f"Indexed **{uploaded_file.name}** ({meta['page_count']} pages, {len(chunks)} chunks)!"
                    )
                    st.rerun()
                except PDFProcessingError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Failed to process PDF: {exc}")

    docs = db.list_documents()
    if not docs:
        st.info("Upload your first PDF document above to start asking grounded questions, summarizing, or generating exam questions.")
        return

    # Document selector bar
    doc_map = {d["id"]: d for d in docs}
    default_id = st.session_state.get("active_doc_id")
    if default_id not in doc_map:
        default_id = docs[0]["id"]
        st.session_state["active_doc_id"] = default_id

    sel_col1, sel_col2, sel_col3 = st.columns([3, 1.4, 0.8])
    with sel_col1:
        selected_doc_id = st.selectbox(
            "Active PDF Document",
            options=[d["id"] for d in docs],
            index=[d["id"] for d in docs].index(default_id),
            format_func=lambda did: f"📘 {doc_map[did]['original_name']} ({doc_map[did]['page_count']} pages • {doc_map[did]['subject']})",
        )
        if selected_doc_id != st.session_state.get("active_doc_id"):
            st.session_state["active_doc_id"] = selected_doc_id
            st.session_state["pdf_session_id"] = f"pdf_{selected_doc_id}_{uuid.uuid4().hex[:6]}"
    active_doc = doc_map[selected_doc_id]

    with sel_col2:
        st.metric("Indexed Chunks", f"{active_doc['chunk_count']} chunks")
    with sel_col3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️ Delete PDF", use_container_width=True):
            rag.delete_document_index(selected_doc_id)
            file_to_del = UPLOAD_DIR / active_doc["filename"]
            if file_to_del.exists():
                file_to_del.unlink()
            db.delete_document(selected_doc_id)
            st.session_state["active_doc_id"] = None
            st.rerun()

    tab_qa, tab_summary, tab_imp = st.tabs(
        ["💬 Ask Questions (RAG)", "📑 Complete PDF Summary", "🎯 Important Exam Questions"]
    )

    # Tab 1: Grounded RAG Q&A
    with tab_qa:
        q_col1, q_col2 = st.columns([4, 1])
        with q_col2:
            if st.button("🆕 Clear Chat View", use_container_width=True):
                st.session_state["pdf_session_id"] = f"pdf_{selected_doc_id}_{uuid.uuid4().hex[:6]}"
                st.rerun()

        pdf_session = st.session_state["pdf_session_id"]
        pdf_history = db.get_chat_messages(session_id=pdf_session, module="pdf_qa")

        for idx, msg in enumerate(pdf_history):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    sources = msg.get("sources") or []
                    if sources:
                        pages_str = "".join(
                            f"<span class='eg-citation-pill'>Page {s['page_number']} (Score {s['score']:.2f})</span>"
                            for s in sources
                        )
                        st.markdown(pages_str, unsafe_allow_html=True)
                        with st.expander("View Retrieved PDF Excerpts"):
                            for s in sources:
                                st.markdown(
                                    f"<div class='eg-source-box'><strong>Page {s['page_number']}</strong><br>{truncate_text(s['text'], 380)}</div>",
                                    unsafe_allow_html=True,
                                )
                    _render_tts_button(msg["content"], msg.get("language", st.session_state["language"]), f"pdf_{msg['id']}_{idx}")

        pdf_q = st.chat_input(f"Ask a question about {active_doc['original_name']}...")
        if pdf_q:
            try:
                cleaned_q = validate_non_empty(pdf_q, "Document Question")
            except ValidationError as exc:
                st.warning(str(exc))
                return

            with st.chat_message("user"):
                st.markdown(cleaned_q)

            db.add_chat_message(
                session_id=pdf_session,
                module="pdf_qa",
                role="user",
                content=cleaned_q,
                language=st.session_state["language"],
                difficulty=st.session_state["difficulty"],
                subject=active_doc["subject"],
                document_id=selected_doc_id,
            )

            with st.chat_message("assistant"):
                with st.spinner("Searching vector index & verifying grounded answer..."):
                    try:
                        rag_res = rag.answer_question(
                            selected_doc_id,
                            cleaned_q,
                            chat_history=pdf_history,
                            language=st.session_state["language"],
                            difficulty=st.session_state["difficulty"],
                            api_key=_active_api_key(),
                            model=_active_model(),
                        )
                        st.markdown(rag_res.answer)
                        serialized_sources = [
                            {
                                "page_number": c.page_number,
                                "score": c.score,
                                "text": c.text,
                            }
                            for c in rag_res.retrieved_chunks
                        ]
                        if not rag_res.found_in_document:
                            st.info("No matching information was found in this uploaded PDF.")
                        elif rag_res.cited_pages:
                            pills = "".join(
                                f"<span class='eg-citation-pill'>Page {p}</span>"
                                for p in rag_res.cited_pages
                            )
                            st.markdown(f"**Referenced Pages:** {pills}", unsafe_allow_html=True)
                            with st.expander("View Retrieved PDF Excerpts"):
                                for s in serialized_sources:
                                    st.markdown(
                                        f"<div class='eg-source-box'><strong>Page {s['page_number']}</strong> (Relevance {s['score']:.2f})<br>{truncate_text(s['text'], 380)}</div>",
                                        unsafe_allow_html=True,
                                    )

                        msg_id = db.add_chat_message(
                            session_id=pdf_session,
                            module="pdf_qa",
                            role="assistant",
                            content=rag_res.answer,
                            language=st.session_state["language"],
                            difficulty=st.session_state["difficulty"],
                            subject=active_doc["subject"],
                            document_id=selected_doc_id,
                            sources=serialized_sources,
                        )
                        _render_tts_button(rag_res.answer, st.session_state["language"], f"pdf_{msg_id}_latest")
                    except Exception as exc:
                        st.error(str(exc))

    # Tab 2: Complete PDF Summary
    with tab_summary:
        s_btn1, s_btn2 = st.columns([1.5, 3.5])
        with s_btn1:
            gen_sum = st.button(
                "📑 Summarize Entire PDF" if not active_doc["summary"] else "🔄 Regenerate Summary",
                type="primary",
                use_container_width=True,
            )
        if gen_sum:
            with st.spinner("Reading all pages and generating structured summary..."):
                try:
                    summary_md = rag.summarize_document(
                        selected_doc_id,
                        language=st.session_state["language"],
                        difficulty=st.session_state["difficulty"],
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                    db.update_document_summary(selected_doc_id, summary_md)
                    active_doc["summary"] = summary_md
                    st.success("Document summary generated!")
                except Exception as exc:
                    st.error(str(exc))

        if active_doc.get("summary"):
            st.markdown(active_doc["summary"])
            dl1, dl2 = st.columns([1.5, 3])
            with dl1:
                st.download_button(
                    "⬇️ Download Summary (.md)",
                    data=active_doc["summary"],
                    file_name=f"{active_doc['original_name']}_summary.md",
                    mime="text/markdown",
                )
            with dl2:
                _render_tts_button(active_doc["summary"], st.session_state["language"], f"sum_{selected_doc_id}")
        else:
            st.info("Click **Summarize Entire PDF** to generate a full page-referenced summary.")

    # Tab 3: Important Questions from PDF
    with tab_imp:
        q_num = st.slider("Number of Important Questions", 3, 15, 8, key="pdf_imp_count")
        if st.button("🎯 Generate Important Questions from PDF", type="primary"):
            with st.spinner("Analyzing document for high-yield exam questions..."):
                try:
                    questions_list = rag.generate_important_questions(
                        selected_doc_id,
                        count=q_num,
                        language=st.session_state["language"],
                        difficulty=st.session_state["difficulty"],
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                    db.update_document_questions(selected_doc_id, questions_list)
                    active_doc["important_questions"] = questions_list
                    st.success(f"Generated {len(questions_list)} exam questions!")
                except Exception as exc:
                    st.error(str(exc))

        imp_qs = active_doc.get("important_questions") or []
        if imp_qs:
            for idx, q in enumerate(imp_qs, start=1):
                q_type = q.get("question_type", "Exam Question")
                pg = q.get("page_reference", "?")
                st.markdown(f"**Q{idx}. [{q_type} • Page {pg}]** {q.get('question', '')}")
                with st.expander(f"View Model Answer (Q{idx})"):
                    st.markdown(q.get("model_answer", ""))
        else:
            st.info("Generate important questions with model answers directly from this PDF.")


# ----------------------------------------------------------------------
# 4. Bilingual Learning (Tamil + English)
# ----------------------------------------------------------------------
def render_bilingual_learning(db: DatabaseManager) -> None:
    _render_section_header(
        "🌐",
        "Bilingual AI Learning Assistant (தமிழ் + English)",
        "Learn in Tamil, English, or side-by-side Bilingual mode with technical translation and simple examples.",
    )
    _require_api_key_banner()

    tab_chat, tab_trans, tab_notes = st.tabs(
        ["💬 Bilingual Tutor Chat", "🔁 Technical Concept Translator", "📒 Bilingual Notes & Summary"]
    )

    with tab_chat:
        b1, b2, b3 = st.columns([2, 1.8, 1])
        with b1:
            bi_subject = _subject_picker("bi_chat")
        with b2:
            bi_lang = st.selectbox(
                "Response Language",
                ["Bilingual (English + Tamil)", "Tamil", "English"],
                key="bi_resp_lang",
            )
        with b3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➕ New Bilingual Chat", use_container_width=True):
                st.session_state["bilingual_session_id"] = f"bi_{uuid.uuid4().hex[:10]}"
                st.rerun()

        bi_session = st.session_state["bilingual_session_id"]
        bi_history = db.get_chat_messages(session_id=bi_session, module="bilingual")

        for idx, msg in enumerate(bi_history):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_tts_button(msg["content"], bi_lang, f"bi_{msg['id']}_{idx}")

        bi_q = st.chat_input("Ask in English or தமிழ் (e.g., 'Explain Photosynthesis in Tamil' / 'நியூட்டன் விதி விளக்குக')...")
        if bi_q:
            try:
                cleaned = validate_non_empty(bi_q, "Bilingual Question")
            except ValidationError as exc:
                st.warning(str(exc))
                return

            with st.chat_message("user"):
                st.markdown(cleaned)
            db.add_chat_message(
                session_id=bi_session,
                module="bilingual",
                role="user",
                content=cleaned,
                language=bi_lang,
                difficulty=st.session_state["difficulty"],
                subject=bi_subject,
            )

            with st.chat_message("assistant"):
                with st.spinner("Generating bilingual explanation..."):
                    try:
                        ans = bilingual_chat(
                            cleaned,
                            history=bi_history,
                            response_language=bi_lang,
                            difficulty=st.session_state["difficulty"],
                            subject=bi_subject,
                            api_key=_active_api_key(),
                            model=_active_model(),
                        )
                        st.markdown(ans)
                        msg_id = db.add_chat_message(
                            session_id=bi_session,
                            module="bilingual",
                            role="assistant",
                            content=ans,
                            language=bi_lang,
                            difficulty=st.session_state["difficulty"],
                            subject=bi_subject,
                        )
                        _render_tts_button(ans, bi_lang, f"bi_{msg_id}_latest")
                    except Exception as exc:
                        st.error(str(exc))

    with tab_trans:
        t1, t2 = st.columns([1.5, 1.5])
        with t1:
            direction = st.selectbox(
                "Translation Direction",
                ["English → Tamil", "Tamil → English"],
                key="bi_dir",
            )
        with t2:
            tr_subject = _subject_picker("bi_tr")

        concept_input = st.text_area(
            "Enter Technical Term, Definition, or Paragraph",
            placeholder="e.g., Electromagnetic Induction, Backpropagation, or ஒளிச்சேர்க்கை...",
            height=110,
            key="bi_concept_input",
        )
        if st.button("🔁 Translate & Explain Concept", type="primary"):
            try:
                valid_text = validate_non_empty(concept_input, "Concept or Text")
                with st.spinner("Translating with academic glossary & examples..."):
                    result = translate_technical_concept(
                        valid_text,
                        direction=direction,
                        subject=tr_subject,
                        difficulty=st.session_state["difficulty"],
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                st.session_state["last_bilingual_translation"] = result
            except ValidationError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("last_bilingual_translation"):
            st.markdown(st.session_state["last_bilingual_translation"])
            _render_tts_button(st.session_state["last_bilingual_translation"], "Tamil", "bi_trans_audio")

    with tab_notes:
        bn1, bn2 = st.columns(2)
        with bn1:
            bn_subject = _subject_picker("bi_notes_subj")
        with bn2:
            bn_topic = st.text_input(
                "Topic for Bilingual Notes",
                placeholder="e.g., Ohm's Law, Cell Division, Binary Search",
                key="bi_notes_topic",
            )
        if st.button("✨ Generate Bilingual Study Notes", type="primary"):
            try:
                valid_topic = validate_non_empty(bn_topic, "Topic")
                with st.spinner("Creating English + தமிழ் study guide..."):
                    notes_md = generate_bilingual_notes(
                        valid_topic,
                        subject=bn_subject,
                        difficulty=st.session_state["difficulty"],
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                st.session_state["last_bi_notes"] = notes_md
                db.add_note(
                    title=f"{valid_topic} (Bilingual)",
                    subject=bn_subject,
                    topic=valid_topic,
                    language="Bilingual (English + Tamil)",
                    difficulty=st.session_state["difficulty"],
                    content_markdown=notes_md,
                )
                st.success("Bilingual notes saved to your Notes Library!")
            except ValidationError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("last_bi_notes"):
            st.markdown(st.session_state["last_bi_notes"])
            st.download_button(
                "⬇️ Download Bilingual Notes (.md)",
                data=st.session_state["last_bi_notes"],
                file_name="bilingual_notes.md",
                mime="text/markdown",
            )


# ----------------------------------------------------------------------
# 5. Smart Quiz Generator
# ----------------------------------------------------------------------
def render_smart_quiz_generator(db: DatabaseManager, rag: RAGPipeline) -> None:
    _render_section_header(
        "📝",
        "Smart AI Quiz Generator & Analytics",
        "Generate adaptive MCQs, True/False, and Short-Answer quizzes from topics or uploaded PDFs — one question at a time.",
    )
    _require_api_key_banner()

    with st.expander("⚙️ Configure New Quiz", expanded=st.session_state.get("quiz_state") is None):
        source_mode = st.radio(
            "Quiz Source",
            ["Topic-Based Quiz", "PDF-Based Quiz"],
            horizontal=True,
            key="quiz_source_mode",
        )

        docs = db.list_documents()
        selected_doc_id = None
        topic = ""
        if source_mode == "PDF-Based Quiz":
            if not docs:
                st.info("No PDFs uploaded yet. Upload a PDF in **PDF Question Answering** first, or choose Topic-Based Quiz.")
                subject = "General Knowledge"
            else:
                doc_map = {d["id"]: d for d in docs}
                selected_doc_id = st.selectbox(
                    "Select Uploaded PDF",
                    options=[d["id"] for d in docs],
                    format_func=lambda did: f"📘 {doc_map[did]['original_name']} ({doc_map[did]['page_count']} pages)",
                    key="quiz_pdf_select",
                )
                subject = doc_map[selected_doc_id]["subject"]
                topic = doc_map[selected_doc_id]["original_name"]
        else:
            qc1, qc2 = st.columns(2)
            with qc1:
                subject = _subject_picker("quiz_subj")
            with qc2:
                topic = st.text_input(
                    "Topic / Chapter",
                    placeholder="e.g., Sorting Algorithms, Thermodynamics, Tenses",
                    key="quiz_topic_input",
                )

        qo1, qo2, qo3 = st.columns([2, 1, 1])
        with qo1:
            q_types = st.multiselect(
                "Question Types",
                ["MCQ", "True/False", "Short Answer"],
                default=["MCQ", "True/False", "Short Answer"],
                key="quiz_types_sel",
            )
        with qo2:
            q_count = st.slider("Questions", 3, 15, 5, key="quiz_count_sel")
        with qo3:
            q_diff = st.selectbox(
                "Difficulty",
                DIFFICULTY_LEVELS,
                index=DIFFICULTY_LEVELS.index(st.session_state["difficulty"]),
                key="quiz_diff_sel",
            )

        if st.button("🚀 Generate Quiz", type="primary"):
            try:
                if source_mode == "Topic-Based Quiz":
                    topic = validate_non_empty(topic, "Topic / Chapter")
                if not q_types:
                    raise ValidationError("Select at least one question type.")
                if source_mode == "PDF-Based Quiz" and selected_doc_id is None:
                    raise ValidationError("Please upload or select a PDF document first.")

                pdf_ctx = ""
                if source_mode == "PDF-Based Quiz" and selected_doc_id is not None:
                    pdf_ctx = rag.get_balanced_document_excerpt(selected_doc_id, max_chars=12000)

                with st.spinner("Generating personalized quiz questions..."):
                    questions = generate_quiz(
                        subject=subject,
                        topic=topic,
                        num_questions=q_count,
                        question_types=q_types,
                        difficulty=q_diff,
                        language=st.session_state["language"],
                        pdf_context=pdf_ctx,
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )

                st.session_state["quiz_state"] = {
                    "title": f"{subject}: {topic}",
                    "source_type": "pdf" if source_mode == "PDF-Based Quiz" else "topic",
                    "document_id": selected_doc_id,
                    "subject": subject,
                    "topic": topic,
                    "difficulty": q_diff,
                    "language": st.session_state["language"],
                    "questions": questions,
                    "answers": {},
                    "current_idx": 0,
                    "submitted": False,
                }
                st.session_state["quiz_evaluation"] = None
                st.rerun()
            except ValidationError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))

    # Active Quiz Runner (One Question at a Time)
    qstate = st.session_state.get("quiz_state")
    if qstate and not qstate["submitted"]:
        questions = qstate["questions"]
        total = len(questions)
        idx = qstate["current_idx"]
        curr_q = questions[idx]
        qid = curr_q["id"]

        st.markdown("---")
        st.subheader(f"📝 {qstate['title']}")
        answered_count = sum(1 for q in questions if str(qstate["answers"].get(q["id"], "")).strip())
        st.progress((idx + 1) / total, text=f"Question {idx + 1} of {total} • Answered: {answered_count}/{total}")

        # Question navigator pills
        nav_cols = st.columns(min(total, 10))
        for i in range(total):
            with nav_cols[i % len(nav_cols)]:
                is_done = bool(str(qstate["answers"].get(questions[i]["id"], "")).strip())
                label = f"{'✓ ' if is_done else ''}Q{i + 1}"
                if st.button(
                    label,
                    key=f"qnav_{i}",
                    type="primary" if i == idx else "secondary",
                    use_container_width=True,
                ):
                    qstate["current_idx"] = i
                    st.rerun()

        st.markdown(
            f"""
            <div class="eg-card">
                <span class="eg-citation-pill">{curr_q['type']}</span>
                <span class="eg-citation-pill">Topic: {curr_q['topic']}</span>
                {f"<span class='eg-citation-pill'>PDF Page {curr_q['page_reference']}</span>" if curr_q.get('page_reference') else ""}
                <h4 style="margin-top:0.75rem;">Q{idx + 1}. {curr_q['question']}</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )

        existing_ans = qstate["answers"].get(qid, "")
        if curr_q["type"] in {"MCQ", "True/False"}:
            options = curr_q.get("options") or ["True", "False"]
            default_opt_idx = options.index(existing_ans) if existing_ans in options else None
            choice = st.radio(
                "Select your answer:",
                options=options,
                index=default_opt_idx,
                key=f"quiz_opt_{qid}",
            )
            if choice is not None:
                qstate["answers"][qid] = choice
        else:
            text_ans = st.text_area(
                "Write your answer:",
                value=existing_ans,
                height=110,
                placeholder="Type a clear, concise explanation...",
                key=f"quiz_short_{qid}",
            )
            qstate["answers"][qid] = text_ans

        b_prev, b_next, b_submit = st.columns([1, 1, 1.5])
        with b_prev:
            if st.button("⬅️ Previous", disabled=(idx == 0), use_container_width=True):
                qstate["current_idx"] = max(0, idx - 1)
                st.rerun()
        with b_next:
            if st.button("Next ➡️", disabled=(idx >= total - 1), use_container_width=True):
                qstate["current_idx"] = min(total - 1, idx + 1)
                st.rerun()
        with b_submit:
            if st.button("✅ Submit Quiz", type="primary", use_container_width=True):
                with st.spinner("Evaluating answers & analyzing topic performance..."):
                    evaluation = evaluate_quiz(
                        questions,
                        qstate["answers"],
                        language=qstate["language"],
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                    qstate["submitted"] = True
                    st.session_state["quiz_evaluation"] = evaluation
                    db.add_quiz_result(
                        quiz_title=qstate["title"],
                        source_type=qstate["source_type"],
                        document_id=qstate["document_id"],
                        subject=qstate["subject"],
                        topic=qstate["topic"],
                        difficulty=qstate["difficulty"],
                        language=qstate["language"],
                        total_questions=evaluation["total_questions"],
                        correct_answers=evaluation["correct_answers"],
                        score_percentage=evaluation["score_percentage"],
                        topic_breakdown=evaluation["topic_breakdown"],
                        weak_topics=evaluation["weak_topics"],
                        questions=evaluation["evaluated_questions"],
                    )
                    st.rerun()

    # Quiz Results Dashboard
    eval_res = st.session_state.get("quiz_evaluation")
    if qstate and qstate["submitted"] and eval_res:
        st.markdown("---")
        st.subheader("📊 Quiz Results Dashboard")

        r1, r2, r3, r4 = st.columns(4)
        pct = eval_res["score_percentage"]
        r1.metric("Score", f"{eval_res['correct_answers']} / {eval_res['total_questions']}")
        r2.metric("Percentage", f"{pct}%")
        grade_badge = "Excellent 🌟" if pct >= 85 else ("Good 👍" if pct >= 65 else "Needs Revision 📚")
        r3.metric("Performance", grade_badge)
        r4.metric("Topics to Revise", str(len(eval_res["weak_topics"])))

        # Topic-wise Breakdown Chart
        tb_rows = [
            {"Topic": t, "Accuracy (%)": data["percentage"]}
            for t, data in eval_res["topic_breakdown"].items()
        ]
        if tb_rows:
            df_tb = pd.DataFrame(tb_rows)
            fig = px.bar(
                df_tb,
                x="Topic",
                y="Accuracy (%)",
                color="Accuracy (%)",
                color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
                range_y=[0, 100],
                title="Topic-wise Performance Analysis",
            )
            fig.update_layout(height=320, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig, use_container_width=True)

        if eval_res["weak_topics"]:
            st.warning(
                "**Recommended Topics for Revision (< 70% accuracy):** "
                + ", ".join(f"`{t}`" for t in eval_res["weak_topics"])
            )
        else:
            st.success("Outstanding! You scored 70%+ across every topic in this quiz.")

        st.markdown("### Detailed Answer Review & Explanations")
        for idx, item in enumerate(eval_res["evaluated_questions"], start=1):
            status_icon = "✅" if item["is_correct"] else ("🟡" if item["points_earned"] > 0 else "❌")
            with st.expander(f"{status_icon} Q{idx}. {truncate_text(item['question'], 100)} ({item['points_earned']}/1.0)"):
                st.markdown(f"**Question:** {item['question']}")
                st.markdown(f"**Your Answer:** {item['user_answer'] or '_Not answered_'}")
                st.markdown(f"**Correct Answer:** {item['correct_answer']}")
                if item.get("grader_feedback"):
                    st.markdown(f"**Feedback:** {item['grader_feedback']}")
                if item.get("explanation"):
                    st.info(f"**Explanation:** {item['explanation']}")
                if item.get("page_reference"):
                    st.caption(f"Reference: PDF Page {item['page_reference']}")


# ----------------------------------------------------------------------
# 6. AI Notes Generator
# ----------------------------------------------------------------------
def render_notes_generator(db: DatabaseManager) -> None:
    _render_section_header(
        "📒",
        "Smart Notes Generator",
        "Transform any topic or lengthy pasted content into concise, structured, exam-ready study notes.",
    )
    _require_api_key_banner()

    n1, n2, n3 = st.columns([1.4, 1.4, 1.2])
    with n1:
        subject = _subject_picker("notes_subj")
    with n2:
        topic = st.text_input("Topic Title", placeholder="e.g., Neural Networks, Chemical Bonding", key="notes_topic")
    with n3:
        style = st.selectbox(
            "Notes Style",
            [
                "Comprehensive Study Notes",
                "Quick Revision Cheatsheet",
                "Exam 2-Mark & 5-Mark Guide",
                "Formula & Definition Sheet",
            ],
            key="notes_style",
        )

    source_text = st.text_area(
        "Optional: Paste Lengthy Chapter / Lecture Text to Condense",
        height=130,
        placeholder="Leave blank to generate notes directly from the Topic Title above...",
        key="notes_source_text",
    )

    if st.button("✨ Generate Smart Notes", type="primary"):
        try:
            valid_topic = validate_non_empty(topic, "Topic Title")
            with st.spinner("Crafting structured smart notes..."):
                md = generate_smart_notes(
                    subject=subject,
                    topic=valid_topic,
                    source_text=source_text,
                    note_style=style,
                    difficulty=st.session_state["difficulty"],
                    language=st.session_state["language"],
                    api_key=_active_api_key(),
                    model=_active_model(),
                )
            db.add_note(
                title=f"{valid_topic} ({style})",
                subject=subject,
                topic=valid_topic,
                language=st.session_state["language"],
                difficulty=st.session_state["difficulty"],
                content_markdown=md,
            )
            st.session_state["latest_note_md"] = md
            st.success("Notes generated and saved to your Notes Library!")
        except ValidationError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(str(exc))

    if st.session_state.get("latest_note_md"):
        st.markdown("---")
        st.markdown(st.session_state["latest_note_md"])
        dl, tts_c = st.columns([1.4, 3])
        with dl:
            st.download_button(
                "⬇️ Download Notes (.md)",
                data=st.session_state["latest_note_md"],
                file_name="edugenius_notes.md",
                mime="text/markdown",
            )
        with tts_c:
            _render_tts_button(st.session_state["latest_note_md"], st.session_state["language"], "latest_notes")

    saved_notes = db.list_notes()
    if saved_notes:
        st.markdown("### 📚 Saved Notes Library")
        for note in saved_notes:
            with st.expander(f"📒 {note['title']} • {note['subject']} • {format_timestamp(note['created_at'])}"):
                st.markdown(note["content_markdown"])
                c_dl, c_del = st.columns([1.5, 1])
                with c_dl:
                    st.download_button(
                        "Download .md",
                        data=note["content_markdown"],
                        file_name=f"note_{note['id']}.md",
                        mime="text/markdown",
                        key=f"dl_note_{note['id']}",
                    )
                with c_del:
                    if st.button("🗑️ Delete", key=f"del_note_{note['id']}"):
                        db.delete_note(note["id"])
                        st.rerun()


# ----------------------------------------------------------------------
# 7. Flashcards
# ----------------------------------------------------------------------
def render_flashcards(db: DatabaseManager, rag: RAGPipeline) -> None:
    _render_section_header(
        "🗂️",
        "AI Flashcards (Active Recall)",
        "Generate interactive flip-cards from any subject topic or uploaded PDF document.",
    )
    _require_api_key_banner()

    with st.expander("➕ Create New Flashcard Deck", expanded=not bool(st.session_state["active_flashcards"])):
        fc_mode = st.radio("Source", ["Topic", "Uploaded PDF"], horizontal=True, key="fc_mode")
        docs = db.list_documents()
        fc_doc_id = None
        fc_topic = ""
        if fc_mode == "Uploaded PDF":
            if not docs:
                st.info("Upload a PDF in **PDF Question Answering** first, or switch to Topic.")
                fc_subject = "General Knowledge"
            else:
                doc_map = {d["id"]: d for d in docs}
                fc_doc_id = st.selectbox(
                    "Select PDF",
                    options=[d["id"] for d in docs],
                    format_func=lambda did: doc_map[did]["original_name"],
                    key="fc_pdf_sel",
                )
                fc_subject = doc_map[fc_doc_id]["subject"]
                fc_topic = doc_map[fc_doc_id]["original_name"]
        else:
            f1, f2 = st.columns(2)
            with f1:
                fc_subject = _subject_picker("fc_subj")
            with f2:
                fc_topic = st.text_input("Topic", placeholder="e.g., Data Structures, Periodic Table", key="fc_topic_in")

        fc_count = st.slider("Number of Flashcards", 4, 15, 8, key="fc_count_slider")
        if st.button("⚡ Generate Flashcards", type="primary"):
            try:
                if fc_mode == "Topic":
                    fc_topic = validate_non_empty(fc_topic, "Topic")
                elif fc_doc_id is None:
                    raise ValidationError("Select an uploaded PDF first.")

                pdf_ctx = (
                    rag.get_balanced_document_excerpt(fc_doc_id, max_chars=10000)
                    if fc_mode == "Uploaded PDF" and fc_doc_id is not None
                    else ""
                )
                with st.spinner("Creating active-recall flashcards..."):
                    cards = generate_flashcards(
                        subject=fc_subject,
                        topic=fc_topic,
                        count=fc_count,
                        difficulty=st.session_state["difficulty"],
                        language=st.session_state["language"],
                        pdf_context=pdf_ctx,
                        api_key=_active_api_key(),
                        model=_active_model(),
                    )
                title = f"{fc_subject} – {fc_topic}"
                db.add_flashcard_deck(
                    title=title,
                    subject=fc_subject,
                    topic=fc_topic,
                    language=st.session_state["language"],
                    cards=cards,
                )
                st.session_state["active_flashcards"] = cards
                st.session_state["fc_index"] = 0
                st.session_state["fc_flipped"] = False
                st.session_state["fc_title"] = title
                st.rerun()
            except ValidationError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))

    cards = st.session_state.get("active_flashcards") or []
    if cards:
        idx = min(st.session_state["fc_index"], len(cards) - 1)
        card = cards[idx]
        mastered_count = sum(1 for c in cards if c.get("mastered"))
        st.subheader(f"🃏 {st.session_state.get('fc_title', 'Active Deck')}")
        st.progress(
            (idx + 1) / len(cards),
            text=f"Card {idx + 1} of {len(cards)} • Mastered: {mastered_count}/{len(cards)}",
        )

        flipped = st.session_state["fc_flipped"]
        card_class = "eg-flashcard eg-flashcard-answer" if flipped else "eg-flashcard"
        tag_text = "ANSWER / EXPLANATION" if flipped else f"QUESTION • {card.get('category', '')}"
        body_text = card["back"] if flipped else card["front"]

        st.markdown(
            f"""
            <div class="{card_class}">
                <div class="eg-flashcard-tag">{tag_text}</div>
                <div class="eg-flashcard-text">{body_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if card.get("hint") and not flipped:
            with st.expander("💡 Show Hint"):
                st.write(card["hint"])

        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            if st.button("⬅️ Prev", disabled=(idx == 0), use_container_width=True):
                st.session_state["fc_index"] = max(0, idx - 1)
                st.session_state["fc_flipped"] = False
                st.rerun()
        with b2:
            if st.button("🔄 Flip Card", type="primary", use_container_width=True):
                st.session_state["fc_flipped"] = not flipped
                st.rerun()
        with b3:
            if st.button("Next ➡️", disabled=(idx >= len(cards) - 1), use_container_width=True):
                st.session_state["fc_index"] = min(len(cards) - 1, idx + 1)
                st.session_state["fc_flipped"] = False
                st.rerun()
        with b4:
            mark_label = "✅ Mastered" if not card.get("mastered") else "↩️ Unmark"
            if st.button(mark_label, use_container_width=True):
                card["mastered"] = not card.get("mastered", False)
                st.rerun()
        with b5:
            if st.button("🔀 Shuffle", use_container_width=True):
                random.shuffle(st.session_state["active_flashcards"])
                st.session_state["fc_index"] = 0
                st.session_state["fc_flipped"] = False
                st.rerun()

    saved_decks = db.list_flashcard_decks()
    if saved_decks:
        st.markdown("### 🗃️ Saved Flashcard Decks")
        for deck in saved_decks:
            dc1, dc2, dc3 = st.columns([3.5, 1, 0.8])
            with dc1:
                st.markdown(f"**{deck['title']}** ({len(deck['cards'])} cards) • {format_timestamp(deck['created_at'])}")
            with dc2:
                if st.button("Load Deck", key=f"load_deck_{deck['id']}", use_container_width=True):
                    st.session_state["active_flashcards"] = deck["cards"]
                    st.session_state["fc_index"] = 0
                    st.session_state["fc_flipped"] = False
                    st.session_state["fc_title"] = deck["title"]
                    st.rerun()
            with dc3:
                if st.button("🗑️", key=f"del_deck_{deck['id']}", use_container_width=True):
                    db.delete_flashcard_deck(deck["id"])
                    st.rerun()


# ----------------------------------------------------------------------
# 8. Study Planner
# ----------------------------------------------------------------------
def render_study_planner(db: DatabaseManager) -> None:
    _render_section_header(
        "📅",
        "AI Study Planner",
        "Build a personalized, realistic study timetable tailored to your exam date, subjects, and daily hours.",
    )
    _require_api_key_banner()

    with st.form("study_planner_form"):
        sp1, sp2 = st.columns([2, 1])
        with sp1:
            goal = st.text_input(
                "Target Exam or Learning Goal",
                placeholder="e.g., Semester 6 Final Exams, GATE CS 2027, TNPSC Group II",
            )
        with sp2:
            target_date = st.date_input(
                "Target Date",
                value=date.today() + timedelta(days=14),
                min_value=date.today() + timedelta(days=1),
            )

        sp3, sp4 = st.columns([2, 1])
        with sp3:
            subjects = st.multiselect(
                "Select Subjects",
                SUBJECT_CATEGORIES[:-1],
                default=["Mathematics", "Computer Science"],
            )
        with sp4:
            daily_hours = st.slider("Daily Study Hours", 1.0, 12.0, 3.5, step=0.5)

        weak_areas = st.text_input(
            "Weak Areas / Specific Topics to Prioritize (Optional)",
            placeholder="e.g., Dynamic Programming, Organic Chemistry Reactions",
        )
        submitted = st.form_submit_button("📅 Generate Personalized Study Plan", type="primary")

    if submitted:
        try:
            valid_goal = validate_non_empty(goal, "Target Goal")
            if not subjects:
                raise ValidationError("Select at least one subject.")
            with st.spinner("Designing your personalized study schedule..."):
                plan = generate_study_plan(
                    goal=valid_goal,
                    subjects=subjects,
                    target_date=target_date,
                    daily_hours=daily_hours,
                    weak_areas=weak_areas,
                    difficulty=st.session_state["difficulty"],
                    language=st.session_state["language"],
                    api_key=_active_api_key(),
                    model=_active_model(),
                )
            db.add_study_plan(
                goal=valid_goal,
                subjects=subjects,
                exam_date=target_date.isoformat(),
                daily_hours=daily_hours,
                difficulty=st.session_state["difficulty"],
                language=st.session_state["language"],
                plan=plan,
            )
            st.session_state["active_study_plan"] = {"goal": valid_goal, "plan": plan}
            st.success("Study plan created and saved!")
        except ValidationError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(str(exc))

    active_sp = st.session_state.get("active_study_plan")
    if active_sp:
        plan = active_sp["plan"]
        st.markdown(f"### 🗓️ Plan: {active_sp['goal']}")
        if plan.get("strategy_overview"):
            st.info(plan["strategy_overview"])

        split = plan.get("daily_time_split") or []
        if split:
            df_split = pd.DataFrame(split)
            if {"activity", "minutes"}.issubset(df_split.columns):
                fig = px.pie(
                    df_split,
                    names="activity",
                    values="minutes",
                    title="Recommended Daily Study Split",
                    color_discrete_sequence=px.colors.sequential.Blues_r,
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

        schedule = plan.get("schedule") or []
        if schedule:
            st.markdown("#### Day-by-Day Schedule")
            rows = []
            for item in schedule:
                rows.append(
                    {
                        "Day / Phase": item.get("day", ""),
                        "Focus Subject": item.get("focus_subject", ""),
                        "Topics": ", ".join(item.get("topics") or []),
                        "Action Tasks": " • ".join(item.get("tasks") or []),
                        "Hours": item.get("duration_hours", ""),
                        "Revision Check": item.get("revision_check", ""),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        tips = plan.get("exam_tips") or []
        if tips:
            st.markdown("#### 💡 Strategy Tips")
            for tip in tips:
                st.markdown(f"- {tip}")

    saved_plans = db.list_study_plans()
    if saved_plans:
        st.markdown("### 📌 Saved Study Plans")
        for sp in saved_plans:
            p1, p2, p3 = st.columns([3.5, 1, 0.8])
            with p1:
                st.markdown(f"**{sp['goal']}** • Target: `{sp['exam_date']}` • {sp['daily_hours']} hrs/day")
            with p2:
                if st.button("View Plan", key=f"view_sp_{sp['id']}", use_container_width=True):
                    st.session_state["active_study_plan"] = {"goal": sp["goal"], "plan": sp["plan"]}
                    st.rerun()
            with p3:
                if st.button("🗑️", key=f"del_sp_{sp['id']}", use_container_width=True):
                    db.delete_study_plan(sp["id"])
                    st.rerun()


# ----------------------------------------------------------------------
# 9. Learning Progress
# ----------------------------------------------------------------------
def render_learning_progress(db: DatabaseManager) -> None:
    _render_section_header(
        "📊",
        "Learning Progress Tracker",
        "Monitor your quiz scores, topic-wise mastery, weak areas, and study milestones.",
    )

    stats = db.get_dashboard_stats()
    quizzes = db.list_quiz_results()

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Quizzes Taken", stats["quizzes_taken"])
    p2.metric("Average Score", f"{stats['average_score']}%")
    best = max((q["score_percentage"] for q in quizzes), default=0.0)
    p3.metric("Best Score", f"{best}%")
    p4.metric("Notes Saved", stats["notes_count"])
    p5.metric("Flashcard Decks", stats["flashcard_decks"])

    if not quizzes:
        st.info("Complete at least one quiz in **Smart Quiz Generator** to unlock progress charts and topic analytics.")
        return

    # Trend chart (chronological)
    chronological = list(reversed(quizzes))
    trend_df = pd.DataFrame(
        [
            {
                "Attempt": idx + 1,
                "Quiz": q["quiz_title"],
                "Score (%)": q["score_percentage"],
                "Subject": q["subject"],
                "Difficulty": q["difficulty"],
            }
            for idx, q in enumerate(chronological)
        ]
    )

    c_left, c_right = st.columns(2)
    with c_left:
        fig_line = px.line(
            trend_df,
            x="Attempt",
            y="Score (%)",
            markers=True,
            hover_data=["Quiz", "Subject", "Difficulty"],
            title="Quiz Score Progression Over Time",
        )
        fig_line.update_traces(line_color="#2563EB", marker_size=9)
        fig_line.update_yaxes(range=[0, 105])
        st.plotly_chart(fig_line, use_container_width=True)

    with c_right:
        subj_df = trend_df.groupby("Subject", as_index=False)["Score (%)"].mean()
        fig_subj = px.bar(
            subj_df,
            x="Subject",
            y="Score (%)",
            color="Score (%)",
            color_continuous_scale="Purples",
            range_y=[0, 100],
            title="Average Accuracy by Subject",
        )
        st.plotly_chart(fig_subj, use_container_width=True)

    # Aggregate weak topics
    weak_counts: dict[str, int] = {}
    for q in quizzes:
        for wt in q.get("weak_topics") or []:
            weak_counts[wt] = weak_counts.get(wt, 0) + 1

    if weak_counts:
        st.warning(
            "**Priority Revision Topics Across Recent Quizzes:** "
            + ", ".join(f"`{k}` ({v}x)" for k, v in sorted(weak_counts.items(), key=lambda x: -x[1]))
        )

    st.markdown("### 🧾 Quiz History")
    for q in quizzes:
        with st.expander(
            f"📝 {q['quiz_title']} — {q['score_percentage']}% ({q['correct_answers']}/{q['total_questions']}) • {q['difficulty']} • {format_timestamp(q['created_at'])}"
        ):
            for idx, item in enumerate(q.get("questions") or [], start=1):
                icon = "✅" if item.get("is_correct") else "❌"
                st.markdown(
                    f"{icon} **Q{idx}.** {item.get('question', '')}  \n"
                    f"Your answer: `{item.get('user_answer') or '—'}` | Correct: `{item.get('correct_answer', '')}`"
                )


# ----------------------------------------------------------------------
# 10. Chat History
# ----------------------------------------------------------------------
def render_chat_history(db: DatabaseManager) -> None:
    _render_section_header(
        "🕘",
        "Chat History",
        "Review, search, export, or resume previous learning conversations across all AI modules.",
    )

    f1, f2, f3 = st.columns([1.5, 2, 1])
    with f1:
        mod_filter = st.selectbox(
            "Filter by Module",
            ["All Modules", "chatbot", "pdf_qa", "bilingual"],
            format_func=lambda m: {
                "All Modules": "All Modules",
                "chatbot": "AI Learning Chatbot",
                "pdf_qa": "PDF Question Answering",
                "bilingual": "Bilingual Learning",
            }.get(m, m),
        )
    with f2:
        search_kw = st.text_input("Search by Keyword or Subject", placeholder="Type keyword...")
    with f3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️ Clear All History", use_container_width=True):
            db.clear_all_chats()
            st.success("All chat history cleared.")
            st.rerun()

    sessions = db.list_chat_sessions(
        module=None if mod_filter == "All Modules" else mod_filter
    )
    if search_kw.strip():
        kw = search_kw.strip().lower()
        sessions = [
            s
            for s in sessions
            if kw in (s.get("first_question") or "").lower()
            or kw in (s.get("subject") or "").lower()
        ]

    if not sessions:
        st.info("No saved chat sessions match your filter yet.")
        return

    module_to_page = {
        "chatbot": ("AI Learning Chatbot", "chatbot_session_id"),
        "pdf_qa": ("PDF Question Answering", "pdf_session_id"),
        "bilingual": ("Bilingual Learning", "bilingual_session_id"),
    }

    for sess in sessions:
        preview = truncate_text(sess.get("first_question") or "Conversation", 75)
        mod_label = sess["module"].upper()
        with st.expander(
            f"[{mod_label}] {preview} • {sess.get('subject', '')} • {sess['message_count']} msgs • {format_timestamp(sess['last_activity'])}"
        ):
            msgs = db.get_chat_messages(session_id=sess["session_id"])
            md_lines = [f"# EduGenius AI Transcript ({sess['module']})\n"]
            for m in msgs:
                speaker = "Student" if m["role"] == "user" else "EduGenius AI"
                st.markdown(f"**{speaker}:** {m['content']}")
                md_lines.append(f"### {speaker}\n{m['content']}\n")

            a1, a2, a3 = st.columns([1.2, 1.2, 1])
            with a1:
                target_page, sess_key = module_to_page.get(
                    sess["module"], ("AI Learning Chatbot", "chatbot_session_id")
                )
                if st.button("↩️ Resume Session", key=f"res_{sess['session_id']}", use_container_width=True):
                    st.session_state[sess_key] = sess["session_id"]
                    _navigate_to(target_page)
                    st.rerun()
            with a2:
                st.download_button(
                    "⬇️ Export .md",
                    data="\n".join(md_lines),
                    file_name=f"{sess['session_id']}.md",
                    mime="text/markdown",
                    key=f"exp_{sess['session_id']}",
                    use_container_width=True,
                )
            with a3:
                if st.button("🗑️ Delete", key=f"del_s_{sess['session_id']}", use_container_width=True):
                    db.delete_chat_session(sess["session_id"])
                    st.rerun()


# ----------------------------------------------------------------------
# 11. Settings
# ----------------------------------------------------------------------
def render_settings(db: DatabaseManager) -> None:
    _render_section_header(
        "⚙️",
        "Settings & API Configuration",
        "Configure your Gemini API key, model selection, default language/difficulty, and theme.",
    )

    st.markdown("### 🔑 Google Gemini API Configuration")
    st.caption(
        "Your API key is kept strictly in runtime memory (or your local `.env` file) and is never hardcoded or exposed."
    )

    current_key = _active_api_key()
    if current_key:
        masked = current_key[:4] + "•" * max(8, len(current_key) - 8) + current_key[-4:]
        st.info(f"Active API Key detected: `{masked}`")
    else:
        st.warning("No Gemini API key detected yet.")

    new_key = st.text_input(
        "Enter Gemini API Key (Session Override)",
        value=st.session_state.get("custom_api_key", ""),
        type="password",
        placeholder="AIza...",
        help="Get a free key from Google AI Studio (aistudio.google.com/apikey).",
    )
    if new_key != st.session_state.get("custom_api_key", ""):
        st.session_state["custom_api_key"] = new_key.strip()

    models_list = st.session_state.get("live_models") or AVAILABLE_MODELS
    cur_model = _active_model()
    if cur_model not in models_list:
        models_list = [cur_model] + list(models_list)

    m_col1, m_col2 = st.columns([2.5, 1.5])
    with m_col1:
        chosen_model = st.selectbox(
            "Gemini Model",
            options=models_list,
            index=models_list.index(cur_model),
        )
        if chosen_model != st.session_state["gemini_model"]:
            st.session_state["gemini_model"] = chosen_model
            db.set_setting("gemini_model", chosen_model)
    with m_col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Live Models", use_container_width=True):
            try:
                live = list_live_gemini_models(_active_api_key())
                st.session_state["live_models"] = live
                st.success(f"Loaded {len(live)} models from Gemini API.")
            except Exception as exc:
                st.error(str(exc))

    if st.button("🧪 Test Gemini API Connection", type="primary"):
        with st.spinner("Testing connectivity with Gemini API..."):
            ok, msg = test_api_connection(api_key=_active_api_key(), model=_active_model())
        if ok:
            st.success(msg)
        else:
            st.error(msg)

    st.markdown("---")
    st.markdown("### 🎛️ Default Learning Preferences")
    pref1, pref2, pref3 = st.columns(3)
    with pref1:
        def_lang = st.selectbox(
            "Default Language",
            SUPPORTED_LANGUAGES,
            index=SUPPORTED_LANGUAGES.index(st.session_state["language"]),
        )
    with pref2:
        def_diff = st.selectbox(
            "Default Difficulty",
            DIFFICULTY_LEVELS,
            index=DIFFICULTY_LEVELS.index(st.session_state["difficulty"]),
        )
    with pref3:
        def_theme = st.selectbox(
            "Theme Mode",
            ["Light", "Dark"],
            index=0 if st.session_state["theme_mode"] == "Light" else 1,
        )

    if st.button("💾 Save Preferences"):
        st.session_state["language"] = def_lang
        st.session_state["difficulty"] = def_diff
        st.session_state["theme_mode"] = def_theme
        db.set_setting("default_language", def_lang)
        db.set_setting("default_difficulty", def_diff)
        db.set_setting("theme_mode", def_theme)
        st.success("Preferences saved!")
        st.rerun()

    st.markdown("---")
    st.markdown("### 🗄️ System & Storage Diagnostics")
    stats = db.get_dashboard_stats()
    st.json(
        {
            "database_path": str(DATABASE_PATH),
            "upload_directory": str(UPLOAD_DIR),
            "active_model": _active_model(),
            "documents_indexed": stats["documents_count"],
            "saved_notes": stats["notes_count"],
            "saved_flashcard_decks": stats["flashcard_decks"],
            "saved_study_plans": stats["study_plans"],
        }
    )


# ----------------------------------------------------------------------
# Main Router
# ----------------------------------------------------------------------
def main() -> None:
    logo_path = ASSETS_DIR / "logo.png"
    st.set_page_config(
        page_title=f"{APP_TITLE} – Smart Learning Assistant",
        page_icon=str(logo_path) if logo_path.exists() else "🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    db = get_db()
    rag = get_rag()
    _init_session_state(db)
    _inject_styles()

    page = _render_sidebar(db)

    if page == "Home Dashboard":
        render_home_dashboard(db)
    elif page == "AI Learning Chatbot":
        render_ai_chatbot(db)
    elif page == "PDF Question Answering":
        render_pdf_qa(db, rag)
    elif page == "Bilingual Learning":
        render_bilingual_learning(db)
    elif page == "Smart Quiz Generator":
        render_smart_quiz_generator(db, rag)
    elif page == "AI Notes Generator":
        render_notes_generator(db)
    elif page == "Flashcards":
        render_flashcards(db, rag)
    elif page == "Study Planner":
        render_study_planner(db)
    elif page == "Learning Progress":
        render_learning_progress(db)
    elif page == "Chat History":
        render_chat_history(db)
    elif page == "Settings":
        render_settings(db)


if __name__ == "__main__":
    main()
