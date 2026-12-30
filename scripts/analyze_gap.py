### 2. scripts/analyze_gap.py (Complete CLI & Agent Engine)
```python
import argparse
import hashlib
import json
import os
import time
import faiss
import fitz
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

class GapAnalysisReport(BaseModel):
    match_status: str = Field(description="One of: 'Strong Match', 'Partial Match', 'Skill Gap', or 'Insufficient Data'")
    evidence_reasoning: str = Field(description="Step-by-step check of what the JD asks for vs. what is explicitly written in the Resume.")
    matching_skills: list[str] = Field(description="Skills explicitly present in BOTH Resume and JD.")
    missing_skills: list[str] = Field(description="Skills required in JD that are strictly ABSENT from the Resume (must never overlap with matching_skills).")
    analysis_summary: str = Field(description="Concise, contradiction-free answer to the user's specific question based on Resume and JD.")
    resume_evidence_quote: str = Field(description="Exact short quote from the Resume or JD supporting the finding.")
    interview_prep_question: str = Field(description="One targeted technical interview question to bridge any gap.")

def extract_text_from_source(client, source_path):
    """Supports .pdf (with Vision OCR fallback) as well as .txt and .md files."""
    if source_path.lower().endswith((".txt", ".md")):
        with open(source_path, "r", encoding="utf-8") as f:
            return [(1, f.read().strip())]

    reader = PdfReader(source_path)
    doc = fitz.open(source_path)
    pages_text = []

    for page_num, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) < 30:
            pix = doc[page_num].get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            ocr_response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                    "Transcribe all text from this document page accurately, preserving headings and bullet points. Output only the extracted text."
                ],
                config=types.GenerateContentConfig(temperature=0.0)
            )
            text = (ocr_response.text or "").strip()
        pages_text.append((page_num + 1, text))
    return pages_text

def chunk_text_blocks(pages_text, doc_type, source_name, chunk_size=500, overlap=100):
    chunks = []
    for page_num, text in pages_text:
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "doc_type": doc_type,
                    "source_file": source_name,
                    "page": page_num
                })
            start += chunk_size - overlap
    return chunks

def get_or_build_index(client, resume_path, jd_paths, jd_text, cache_dir=".rag_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    sig_parts = [resume_path, str(os.path.getmtime(resume_path))] + jd_paths + [jd_text or ""]
    cache_key = hashlib.md5("|".join(sig_parts).encode()).hexdigest()[:12]
    chunks_cache = os.path.join(cache_dir, f"{cache_key}_chunks.json")
    faiss_cache = os.path.join(cache_dir, f"{cache_key}.faiss")

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    if os.path.exists(chunks_cache) and os.path.exists(faiss_cache):
        with open(chunks_cache, "r", encoding="utf-8") as f:
            chunks_db = json.load(f)
        index = faiss.read_index(faiss_cache)
    else:
        chunks_db = chunk_text_blocks(
            extract_text_from_source(client, resume_path), "RESUME", os.path.basename(resume_path)
        )
        for jd in jd_paths:
            chunks_db.extend(chunk_text_blocks(
                extract_text_from_source(client, jd), "JOB_DESCRIPTION", os.path.basename(jd)
            ))
        if jd_text:
            chunks_db.extend(chunk_text_blocks([(1, jd_text.strip())], "JOB_DESCRIPTION", "inline_jd_text"))

        texts = [c["text"] for c in chunks_db]
        embeddings = embed_model.encode(texts, normalize_embeddings=True).astype("float32")
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        with open(chunks_cache, "w", encoding="utf-8") as f:
            json.dump(chunks_db, f)
        faiss.write_index(index, faiss_cache)

    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks_db])
    return chunks_db, embed_model, index, bm25

def hybrid_retrieve(query, chunks_db, embed_model, index, bm25, alpha=0.6):
    q_vec = embed_model.encode([query], normalize_embeddings=True).astype("float32")
    sem_scores, sem_indices = index.search(q_vec, len(chunks_db))
    semantic_dict = {idx: score for idx, score in zip(sem_indices[0], sem_scores[0])}

    bm25_raw = bm25.get_scores(query.lower().split())
    max_bm25 = max(bm25_raw) if max(bm25_raw) > 0 else 1.0
    bm25_norm = bm25_raw / max_bm25

    hybrid_results = [
        (idx, float((alpha * semantic_dict[idx]) + ((1 - alpha) * bm25_norm[idx])), float(semantic_dict[idx]))
        for idx in range(len(chunks_db))
    ]
    hybrid_results.sort(key=lambda x: x[1], reverse=True)
    return hybrid_results

def analyze_gap(client, query, chunks_db, embed_model, index, bm25, chat_history=None, semantic_threshold=0.28):
    # Enrich retrieval query with recent user turn if available for follow-ups
    retrieval_query = f"{chat_history[-1]['user']} {query}" if chat_history else query

    all_ranked = hybrid_retrieve(retrieval_query, chunks_db, embed_model, index, bm25)
    resume_hits = [r for r in all_ranked if chunks_db[r[0]]["doc_type"] == "RESUME"][:3]
    jd_hits = [r for r in all_ranked if chunks_db[r[0]]["doc_type"] == "JOB_DESCRIPTION"][:3]
    results = resume_hits + jd_hits

    if not results:
        return {"match_status": "Insufficient Data", "analysis_summary": "No readable text found in provided inputs."}

    top_hybrid_score = max(r[1] for r in results)
    top_semantic_score = max(r[2] for r in results)

    if top_semantic_score < semantic_threshold:
        return {
            "match_status": "Insufficient Data",
            "semantic_confidence": round(top_semantic_score, 3),
            "analysis_summary": "Query does not match content in the provided Resume or Job Description."
        }

    context = "\n\n---\n\n".join(
        f"[{chunks_db[idx]['doc_type']} | File: {chunks_db[idx]['source_file']} | Page: {chunks_db[idx]['page']}]\n{chunks_db[idx]['text']}"
        for idx, _, _ in results
    )

    history_text = ""
    if chat_history:
        recent = chat_history[-3:]
        history_text = "Recent Conversation:\n" + "\n".join(
            f"User: {turn['user']}\nAssistant Summary: {turn['assistant']}" for turn in recent
        ) + "\n\n"

    system_instruction = (
        "You are an expert technical recruiter and career coach. Answer the user's custom question by comparing "
        "the candidate's RESUME against the JOB_DESCRIPTION using ONLY the provided context. Never invent skills. "
        "Ensure matching_skills and missing_skills are mutually exclusive."
    )

    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=f"{history_text}Context:\n{context}\n\nUser Question: {query}",
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=GapAnalysisReport,
                    temperature=0.1
                )
            )
            break
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and attempt < 4:
                time.sleep(3 * (2 ** attempt))
            else:
                raise e

    report = json.loads(response.text)
    report["retrieval_confidence"] = round(top_hybrid_score, 3)
    report["semantic_confidence"] = round(top_semantic_score, 3)
    return report

if _name_ == "_main_":
    parser = argparse.ArgumentParser(description="Resume vs. Job Description RAG Gap Analyzer")
    parser.add_argument("--resume", required=True, help="Path to Resume (.pdf, .txt, or .md)")
    parser.add_argument("--jd", nargs="*", default=[], help="Path(s) to Job Description file(s) (.pdf, .txt, or .md)")
    parser.add_argument("--jd-text", default="", help="Raw Job Description text string")
    parser.add_argument(
        "--query",
        default="Perform a comprehensive gap audit comparing technical skills, project experience, and qualifications against the job requirements.",
        help="Any custom question or full audit request"
    )
    parser.add_argument("--interactive", action="store_true", help="Launch multi-turn interactive Q&A loop")
    args = parser.parse_args()

    if not args.jd and not args.jd_text:
        parser.error("Provide at least one --jd file or --jd-text string.")
    if not os.environ.get("GEMINI_API_KEY"):
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client()
    chunks_db, embed_model, index, bm25 = get_or_build_index(client, args.resume, args.jd, args.jd_text)

    if args.interactive:
        print("Interactive Resume-JD Q&A ready! Ask any custom question (type 'exit' to quit).\n")
        history = []
        while True:
            user_q = input("You: ").strip()
            if user_q.lower() in ("exit", "quit"):
                break
            if not user_q:
                continue
            output = analyze_gap(client, user_q, chunks_db, embed_model, index, bm25, chat_history=history)
            history.append({"user": user_q, "assistant": output.get("analysis_summary", "")})
            print(json.dumps(output, indent=2), "\n")
    else:
        output = analyze_gap(client, args.query, chunks_db, embed_model, index, bm25)
        print(json.dumps(output, indent=2))
