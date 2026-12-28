# Resume vs. Job Description RAG Gap Analyzer

https://github.com/user-attachments/assets/92ac5eee-f534-4084-a8a7-6322a6bfa9b2

An end-to-end, framework-free Retrieval-Augmented Generation (RAG) pipeline built in Python to compare candidate resumes against target job descriptions, identify skill gaps, and generate tailored technical interview questions.

## Architecture & Tech Stack
* *Document Ingestion (pypdf):* Multi-PDF extraction with sliding-window chunking (500 chars, 100 overlap) and metadata isolation (RESUME vs. JOB_DESCRIPTION, source filename, page number).
* *Hybrid Retrieval (Sentence-Transformers + FAISS + BM25):* Combines dense cosine similarity (all-MiniLM-L6-v2 + IndexFlatIP) with sparse keyword matching (BM25Okapi) using balanced dual-document top-$k$ retrieval.
* *Structured Generation & Guardrails (Gemini API + Pydantic):* Enforces strict JSON schema outputs, confidence-threshold refusal (< 0.35) to block out-of-scope hallucinations, and automatic retry handling for transient API spikes.
* *Automated Evaluation (LLM-as-a-Judge):* Evaluates retrieval grounding and adversarial refusal across domain and out-of-scope test queries.

## Quickstart
1. Click the *Open in Colab* badge at the top of resume_jd_rag_analyzer.ipynb.
2. Add your GEMINI_API_KEY from [Google AI Studio](https://google.com) to *Colab Secrets*.
3. Run all cells and upload your Resume PDF and target Job Description PDF(s).
