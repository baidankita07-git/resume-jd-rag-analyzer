---
name: resume-jd-rag-analyzer
description: Compare a candidate's Resume against one or more Job Descriptions (.pdf, .txt, .md, or raw text) using Hybrid Search (FAISS + BM25), Vision OCR fallback, disk index caching, and Gemini structured JSON gap analysis.
---

# Resume vs. Job Description RAG Gap Analyzer

Use this skill whenever a user asks any question comparing their resume against a job description—such as identifying missing skills, evaluating project alignment, rewriting resume bullets, checking experience requirements, or generating tailored interview questions.

## Prerequisites
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
