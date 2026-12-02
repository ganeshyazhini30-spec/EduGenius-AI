"""Complete Retrieval-Augmented Generation (RAG) pipeline with FAISS, embeddings, and Gemini."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import (
    EMBEDDING_MODEL_NAME,
    TOP_K_RESULTS,
    VECTOR_STORE_DIR,
    difficulty_instruction,
    generate_ai_response,
    language_instruction,
)
from pdf_processor import TextChunk
from utils import extract_json_from_response

_ST_MODEL_CACHE: dict[str, Any] = {}


@dataclass
class RetrievedChunk:
    """A retrieved PDF chunk with similarity score."""

    chunk_index: int
    page_number: int
    text: str
    score: float


@dataclass
class RAGAnswer:
    """Structured RAG response with grounding flag and page citations."""

    answer: str
    found_in_document: bool
    cited_pages: list[int]
    retrieved_chunks: list[RetrievedChunk]


class EmbeddingProvider:
    """Provides normalized dense vectors using SentenceTransformers with TF-IDF fallback."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._st_model = None
        self._st_failed = False

    def _get_st_model(self):
        if self._st_failed:
            return None
        if self.model_name in _ST_MODEL_CACHE:
            return _ST_MODEL_CACHE[self.model_name]
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            _ST_MODEL_CACHE[self.model_name] = model
            self._st_model = model
            return model
        except Exception:
            self._st_failed = True
            return None

    def encode_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
        """Encode texts into L2-normalized float32 embeddings and return (vectors, backend_id)."""
        st_model = self._get_st_model()
        if st_model is not None:
            vectors = st_model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32), f"st:{self.model_name}"

        # Deterministic offline fallback using character + word TF-IDF
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1024, sublinear_tf=True)
        mat = vectorizer.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms, "tfidf:local"


class RAGPipeline:
    """Manages FAISS vector indexing, retrieval, grounded QA, summarization, and PDF questions."""

    def __init__(self, vector_store_dir: str | Path = VECTOR_STORE_DIR) -> None:
        self.vector_store_dir = Path(vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = EmbeddingProvider()

    def _index_path(self, doc_id: int) -> Path:
        return self.vector_store_dir / f"doc_{doc_id}.index"

    def _chunks_path(self, doc_id: int) -> Path:
        return self.vector_store_dir / f"doc_{doc_id}_chunks.json"

    def _meta_path(self, doc_id: int) -> Path:
        return self.vector_store_dir / f"doc_{doc_id}_meta.json"

    def index_document(self, doc_id: int, chunks: list[TextChunk]) -> int:
        """Embed all document chunks and persist a FAISS IndexFlatIP + metadata."""
        if not chunks:
            raise ValueError("Cannot index an empty list of document chunks.")

        texts = [c.text for c in chunks]
        vectors, backend_id = self.embedder.encode_texts(texts)

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        faiss.write_index(index, str(self._index_path(doc_id)))

        serialized_chunks = [
            {
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "text": c.text,
            }
            for c in chunks
        ]
        self._chunks_path(doc_id).write_text(
            json.dumps(serialized_chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._meta_path(doc_id).write_text(
            json.dumps({"backend": backend_id, "dim": int(dim), "count": len(chunks)}, indent=2),
            encoding="utf-8",
        )
        return len(chunks)

    def load_chunks(self, doc_id: int) -> list[dict[str, Any]]:
        """Load stored chunk dictionaries for a document."""
        path = self._chunks_path(doc_id)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def delete_document_index(self, doc_id: int) -> None:
        """Remove persisted FAISS index and chunk files for a document."""
        for p in (self._index_path(doc_id), self._chunks_path(doc_id), self._meta_path(doc_id)):
            if p.exists():
                p.unlink()

    @staticmethod
    def _keyword_overlap_score(query: str, text: str) -> float:
        """Compute lightweight lexical overlap boost for exact technical term matching."""
        q_tokens = {t for t in re.findall(r"[\w\u0B80-\u0BFF]{2,}", query.lower())}
        if not q_tokens:
            return 0.0
        t_tokens = set(re.findall(r"[\w\u0B80-\u0BFF]{2,}", text.lower()))
        return len(q_tokens & t_tokens) / len(q_tokens)

    def retrieve(
        self, doc_id: int, query: str, top_k: int = TOP_K_RESULTS
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks from a document's FAISS index."""
        stored_chunks = self.load_chunks(doc_id)
        if not stored_chunks:
            return []

        index_file = self._index_path(doc_id)
        meta_file = self._meta_path(doc_id)
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

        st_model = self.embedder._get_st_model()
        if st_model is not None and index_file.exists() and str(meta.get("backend", "")).startswith("st:"):
            index = faiss.read_index(str(index_file))
            q_vec = st_model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            q_vec = np.asarray(q_vec, dtype=np.float32)
            k = min(max(top_k * 2, top_k), len(stored_chunks))
            scores, indices = index.search(q_vec, k)
            candidates: list[RetrievedChunk] = []
            for sim, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(stored_chunks):
                    continue
                item = stored_chunks[idx]
                kw = self._keyword_overlap_score(query, item["text"])
                blended = float(0.8 * max(0.0, sim) + 0.2 * kw)
                candidates.append(
                    RetrievedChunk(
                        chunk_index=item["chunk_index"],
                        page_number=item["page_number"],
                        text=item["text"],
                        score=round(blended, 4),
                    )
                )
            candidates.sort(key=lambda c: c.score, reverse=True)
            return candidates[:top_k]

        # TF-IDF + FAISS fallback when SentenceTransformer is offline or index used TF-IDF
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [c["text"] for c in stored_chunks]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2048, sublinear_tf=True)
        doc_mat = vectorizer.fit_transform(corpus).toarray().astype(np.float32)
        q_mat = vectorizer.transform([query]).toarray().astype(np.float32)

        doc_norms = np.linalg.norm(doc_mat, axis=1, keepdims=True)
        doc_norms[doc_norms == 0] = 1.0
        doc_mat = doc_mat / doc_norms

        q_norm = np.linalg.norm(q_mat, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        q_mat = q_mat / q_norm

        index = faiss.IndexFlatIP(doc_mat.shape[1])
        index.add(doc_mat)
        k = min(top_k, len(stored_chunks))
        scores, indices = index.search(q_mat, k)

        results: list[RetrievedChunk] = []
        for sim, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(stored_chunks):
                continue
            item = stored_chunks[idx]
            kw = self._keyword_overlap_score(query, item["text"])
            blended = float(0.65 * max(0.0, sim) + 0.35 * kw)
            results.append(
                RetrievedChunk(
                    chunk_index=item["chunk_index"],
                    page_number=item["page_number"],
                    text=item["text"],
                    score=round(blended, 4),
                )
            )
        results.sort(key=lambda c: c.score, reverse=True)
        return results

    def answer_question(
        self,
        doc_id: int,
        question: str,
        *,
        chat_history: list[dict[str, Any]] | None = None,
        language: str = "English",
        difficulty: str = "Intermediate",
        api_key: str | None = None,
        model: str | None = None,
        top_k: int = TOP_K_RESULTS,
    ) -> RAGAnswer:
        """Answer a user question strictly grounded in retrieved PDF chunks with page citations."""
        retrieved = self.retrieve(doc_id, question, top_k=top_k)
        if not retrieved:
            not_found_msg = (
                "பதிவேற்றப்பட்ட ஆவணத்தில் இந்தத் தகவல் இல்லை."
                if language == "Tamil"
                else "This information is not available in the uploaded document."
            )
            return RAGAnswer(
                answer=not_found_msg,
                found_in_document=False,
                cited_pages=[],
                retrieved_chunks=[],
            )

        context_blocks = "\n\n".join(
            f"[Page {c.page_number} | Relevance: {c.score:.2f}]\n{c.text}"
            for c in retrieved
        )

        history_str = ""
        if chat_history:
            recent = chat_history[-6:]
            history_str = "\n".join(
                f"{'Student' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}"
                for m in recent
            )

        system_instruction = (
            "You are EduGenius AI's Document Question-Answering Assistant.\n"
            f"{language_instruction(language)}\n"
            f"{difficulty_instruction(difficulty)}\n\n"
            "CRITICAL GROUNDING RULES:\n"
            "1. Answer ONLY using facts explicitly present in the provided PDF Excerpts.\n"
            "2. NEVER invent facts, external definitions, or unsupported claims.\n"
            "3. Cite page numbers inline like [Page 3] whenever referencing facts.\n"
            "4. If the provided excerpts do NOT contain the answer to the question, set `found_in_document` to false "
            "and set `answer` to: 'This information is not available in the uploaded document.' "
            "(or in Tamil if Tamil is selected: 'பதிவேற்றப்பட்ட ஆவணத்தில் இந்தத் தகவல் இல்லை.').\n"
            "5. Return valid JSON ONLY with keys: `found_in_document` (boolean), `answer` (string in Markdown), `cited_pages` (array of integers)."
        )

        prompt = (
            f"PDF Excerpts:\n{context_blocks}\n\n"
            + (f"Recent Follow-up Conversation:\n{history_str}\n\n" if history_str else "")
            + f"Student Question:\n{question.strip()}"
        )

        raw = generate_ai_response(
            prompt,
            system_instruction=system_instruction,
            model=model,
            api_key=api_key,
            temperature=0.15,
            max_output_tokens=2048,
            response_mime_type="application/json",
        )

        try:
            parsed = extract_json_from_response(raw)
            found = bool(parsed.get("found_in_document", True))
            answer_text = str(parsed.get("answer") or "").strip()
            cited_pages = sorted(
                {int(p) for p in (parsed.get("cited_pages") or []) if isinstance(p, (int, float)) or str(p).isdigit()}
            )
            if not found:
                cited_pages = []
            elif not cited_pages:
                cited_pages = sorted({c.page_number for c in retrieved[:3]})
            return RAGAnswer(
                answer=answer_text or "This information is not available in the uploaded document.",
                found_in_document=found,
                cited_pages=cited_pages,
                retrieved_chunks=retrieved if found else [],
            )
        except Exception:
            # Graceful fallback if model returned prose instead of strict JSON
            lower_raw = raw.lower()
            not_found = "not available in the uploaded document" in lower_raw or "தகவல் இல்லை" in raw
            return RAGAnswer(
                answer=raw.strip(),
                found_in_document=not not_found,
                cited_pages=[] if not_found else sorted({c.page_number for c in retrieved[:3]}),
                retrieved_chunks=[] if not_found else retrieved,
            )

    def get_balanced_document_excerpt(self, doc_id: int, max_chars: int = 16000) -> str:
        """Assemble a page-tagged excerpt spanning the entire PDF for summaries and quizzes."""
        chunks = self.load_chunks(doc_id)
        if not chunks:
            return ""

        total_chars = sum(len(c["text"]) for c in chunks)
        if total_chars <= max_chars:
            return "\n\n".join(f"[Page {c['page_number']}]\n{c['text']}" for c in chunks)

        # Sample evenly across chunks so start, middle, and end of the PDF are covered
        step = max(1, len(chunks) // 16)
        selected = chunks[::step]
        parts: list[str] = []
        used = 0
        for c in selected:
            block = f"[Page {c['page_number']}]\n{c['text']}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def summarize_document(
        self,
        doc_id: int,
        *,
        language: str = "English",
        difficulty: str = "Intermediate",
        api_key: str | None = None,
        model: str | None = None,
    ) -> str:
        """Generate a comprehensive structured summary of the uploaded PDF document."""
        chunks = self.load_chunks(doc_id)
        if not chunks:
            raise ValueError("No document content available to summarize.")

        total_chars = sum(len(c["text"]) for c in chunks)
        sys_prompt = (
            "You are EduGenius AI's Academic Document Summarizer.\n"
            f"{language_instruction(language)}\n"
            f"{difficulty_instruction(difficulty)}\n"
            "Summarize strictly from the provided PDF content and cite page numbers like [Page X]. "
            "Include:\n"
            "1. **Executive Overview**\n"
            "2. **Key Topics & Page-by-Page Breakdown**\n"
            "3. **Important Definitions / Formulas**\n"
            "4. **Quick Revision Takeaways**"
        )

        if total_chars <= 22000:
            doc_text = "\n\n".join(f"[Page {c['page_number']}]\n{c['text']}" for c in chunks)
            return generate_ai_response(
                f"Summarize the following complete PDF document:\n\n{doc_text}",
                system_instruction=sys_prompt,
                model=model,
                api_key=api_key,
                temperature=0.25,
                max_output_tokens=2500,
            )

        # Hierarchical map-reduce summary for large textbooks
        batch_summaries: list[str] = []
        batch: list[str] = []
        batch_chars = 0
        for c in chunks:
            entry = f"[Page {c['page_number']}] {c['text']}"
            if batch_chars + len(entry) > 12000 and batch:
                batch_text = "\n\n".join(batch)
                partial = generate_ai_response(
                    f"Extract all key concepts, definitions, and page numbers from this section:\n\n{batch_text}",
                    system_instruction="Be concise, accurate, and preserve [Page X] references.",
                    model=model,
                    api_key=api_key,
                    temperature=0.2,
                    max_output_tokens=900,
                )
                batch_summaries.append(partial)
                batch = []
                batch_chars = 0
            batch.append(entry)
            batch_chars += len(entry)

        if batch:
            batch_text = "\n\n".join(batch)
            partial = generate_ai_response(
                f"Extract all key concepts, definitions, and page numbers from this section:\n\n{batch_text}",
                system_instruction="Be concise, accurate, and preserve [Page X] references.",
                model=model,
                api_key=api_key,
                temperature=0.2,
                max_output_tokens=900,
            )
            batch_summaries.append(partial)

        combined = "\n\n---\n\n".join(batch_summaries)
        return generate_ai_response(
            f"Synthesize these section summaries into one cohesive document summary:\n\n{combined}",
            system_instruction=sys_prompt,
            model=model,
            api_key=api_key,
            temperature=0.25,
            max_output_tokens=2500,
        )

    def generate_important_questions(
        self,
        doc_id: int,
        *,
        count: int = 8,
        language: str = "English",
        difficulty: str = "Intermediate",
        api_key: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate important exam-oriented questions and model answers from an uploaded PDF."""
        excerpt = self.get_balanced_document_excerpt(doc_id, max_chars=16000)
        if not excerpt:
            raise ValueError("No document content available to generate questions.")

        sys_prompt = (
            "You are an expert academic examiner.\n"
            f"{language_instruction(language)}\n"
            f"{difficulty_instruction(difficulty)}\n"
            "Generate important exam-oriented questions strictly grounded in the provided PDF excerpts. "
            "Return a JSON array of objects, each containing:\n"
            "- `question`: string\n"
            "- `question_type`: string ('Short Answer' | 'Long Answer' | 'Conceptual')\n"
            "- `page_reference`: integer\n"
            "- `model_answer`: string (concise, accurate answer based strictly on the PDF)"
        )

        raw = generate_ai_response(
            f"Generate {count} important questions from this PDF:\n\n{excerpt}",
            system_instruction=sys_prompt,
            model=model,
            api_key=api_key,
            temperature=0.3,
            max_output_tokens=2500,
            response_mime_type="application/json",
        )

        parsed = extract_json_from_response(raw)
        if isinstance(parsed, dict) and "questions" in parsed:
            parsed = parsed["questions"]
        if not isinstance(parsed, list):
            raise ValueError("AI did not return a valid list of questions.")
        return parsed
