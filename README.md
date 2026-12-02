# EduGenius AI – Smart Bilingual Learning Assistant

**EduGenius AI** is a complete, modular, AI-powered educational assistant built with **Streamlit**, **Google Gemini API (`google-genai`)**, **FAISS**, **SentenceTransformers**, **PyMuPDF**, and **SQLite**. It helps school, college, university students, and competitive exam aspirants learn effectively in **English and Tamil (தமிழ்)**.

---

## Core Innovations

1. **AI-Powered PDF Question Answering (RAG)**
   - Upload PDF textbooks, lecture notes, or assignments (with validation for corrupted, empty, or password-protected PDFs).
   - Extracts page-indexed text via **PyMuPDF** (`pypdf` fallback) and splits into semantic overlapping chunks.
   - Generates multilingual vector embeddings (`paraphrase-multilingual-MiniLM-L12-v2` with TF-IDF fallback) and indexes them in **FAISS (`IndexFlatIP`)**.
   - Retrieves top-k relevant chunks and generates strictly grounded answers with **`[Page X]`** citations.
   - Clearly reports *"This information is not available in the uploaded document."* when content is absent.
   - Includes **Complete PDF Summarizer** and **Important Exam Question Generator**.

2. **Bilingual AI Learning Assistant (Tamil + English)**
   - Full **English**, **Tamil (தமிழ்)**, and **Bilingual (English + Tamil)** response modes.
   - Understands queries in English, Tamil script, or Tanglish across Beginner, Intermediate, and Advanced difficulty levels.
   - Includes a **Technical Concept Translator (EN ↔ TA)** with real-world examples and bilingual glossary tables, plus **Bilingual Notes & Summary** generation.

3. **Smart AI Quiz Generator & Analytics**
   - Generates adaptive quizzes from **any Subject/Topic** or directly from **Uploaded PDFs**.
   - Supports **MCQs**, **True/False**, and **Short-Answer** questions one at a time.
   - Evaluates answers automatically (exact grading + semantic short-answer grading), computes scores and topic-wise accuracy, recommends weak topics for revision, and saves all results to **SQLite**.

---

## Supporting Modules

- **AI Learning Chatbot & Step-by-Step Doubt Solver** across 12+ subjects + Custom Subjects
- **Smart Notes Generator** (condense lengthy chapters into structured revision sheets)
- **AI Flashcards** (interactive flip-cards with hints, shuffle, and mastery tracking)
- **AI Study Planner** (personalized day-by-day study schedules with time-split charts)
- **Learning Progress Tracker** (Plotly trend & mastery analytics)
- **Chat History** (filter, search, resume, and export transcripts as Markdown)
- **Text-to-Speech (TTS)** audio playback via `gTTS`
- **Light & Dark Themes** with responsive desktop/mobile layout

---

## Project Architecture

```
EduGenius-AI/
├── app.py                  # Main Streamlit UI, sidebar navigation & 11-module router
├── config.py               # Environment config, Gemini SDK wrapper, prompt builders
├── chatbot.py              # AI tutor, Subject starter modules & Doubt Solver
├── pdf_processor.py        # PDF validation, PyMuPDF/pypdf extraction & page chunking
├── rag_pipeline.py         # FAISS vector store, multilingual embeddings & grounded RAG QA
├── bilingual.py            # Tamil + English tutor, concept translator & bilingual notes
├── quiz_generator.py       # Topic/PDF quiz generator & evaluation engine
├── notes_generator.py      # Smart Notes & exam-oriented condensers
├── flashcards.py           # Active-recall flashcard generator
├── study_planner.py        # Personalized study schedule generator
├── database.py             # SQLite persistence layer (docs, chats, quizzes, plans, settings)
├── utils.py                # Input/file validation, JSON parsing, TTS & error formatting
├── assets/
│   ├── logo.png            # EduGenius AI icon
│   └── styles.css          # Responsive blue-purple UI styles (Light/Dark)
├── data/                   # Runtime SQLite DB, uploaded PDFs, FAISS vector indices
├── tests/
│   └── test_edugenius.py   # Automated pytest suite
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Local Setup & Running on Localhost

### 1. Clone or Open Project Directory
```bash
cd EduGenius-AI
```

### 2. Create & Activate Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey)):
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```
*(You can also enter or test your Gemini API key directly in the app's **Settings** page.)*

### 5. Run Tests
```bash
pytest tests/test_edugenius.py -v
```

### 6. Launch on Localhost
```bash
streamlit run app.py --server.port 8501
```
Open **http://localhost:8501** in your browser.

---

## Deployment Guide (GitHub + Render)

### 1. Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: EduGenius AI Smart Learning Assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/EduGenius-AI.git
git push -u origin main
```

### 2. Deploy on Render
1. Sign in to [Render](https://render.com) and click **New + -> Web Service**.
2. Connect your `EduGenius-AI` GitHub repository.
3. Configure service settings:
   - **Runtime:** Python 3.11
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
4. Under **Environment Variables**, add:
   - `GEMINI_API_KEY` = `<your-api-key>`
   - `GEMINI_MODEL` = `gemini-2.5-flash`
5. Click **Create Web Service** and verify the live URL once the build succeeds.
