# 🧠 AI Resume & Career Suite

> A full-stack AI career tool built with **FastAPI + LangChain + FAISS + Streamlit**.
> Analyze, rewrite, tailor, and match resumes — generate cover letters, prepare for interviews, and get AI-powered feedback. Supports **Gemini, OpenAI, and HuggingFace** LLMs.

---

## ✨ Features (8 AI-Powered Tools)

| # | Feature | Endpoint | Description |
|---|---|---|---|
| 1 | 🔍 **ATS Analyzer** | `POST /analyze` | Resume vs JD match score, skill gap, strengths & weaknesses |
| 2 | ✍️ **Resume Rewriter** | `POST /resume/rewrite` | AI rewrites every bullet — ATS-friendly, strong action verbs |
| 3 | 🎯 **Deep JD Matcher** | `POST /resume/match` | Semantic + keyword score, top 20 missing ATS keywords |
| 4 | 🔧 **Resume Tailor** | `POST /resume/tailor` | JD-specific resume tailoring, score before vs after |
| 5 | ✉️ **Cover Letter** | `POST /cover-letter/generate` | 5 styles: formal, friendly, startup, corporate, research |
| 6 | 🎤 **Interview Prep** | `POST /interview/questions` | 25 questions across 5 categories with expected topics |
| 7 | 📝 **Answer Evaluator** | `POST /interview/evaluate` | Score answer on 7 dimensions + ideal answer + study plan |
| 8 | 💬 **AI Chat** | `POST /chat` | Resume-aware AI assistant with conversation memory |

---

## 🚀 Quick Start

### 1. Clone & navigate
```bash
cd resume-screening
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS/Linux
```

Edit `.env` and add your Gemini API key (free):
```
GOOGLE_API_KEY=your_key_here
```

Get a free Gemini key → https://aistudio.google.com/

### 5. Start the FastAPI backend
```bash
uvicorn main:app --reload --port 8000
```

### 6. Start the Streamlit frontend (new terminal)
```bash
streamlit run app.py
```

Visit: **http://localhost:8501**
API Docs: **http://localhost:8000/docs**

---

## 📁 Project Structure

```
resume-screening/
│
├── app.py                        # Streamlit UI (8 feature tabs)
├── main.py                       # FastAPI server (entry point + original endpoints)
├── config.py                     # Centralized configuration
├── llm_factory.py                # LLM factory (Gemini / OpenAI / HuggingFace)
├── rag_pipeline.py               # FAISS vector search pipeline
├── requirements.txt
├── .env.example
│
├── routers/                      # FastAPI route handlers (thin layer)
│   ├── resume.py                 # /resume/rewrite, /resume/match, /resume/tailor
│   ├── cover_letter.py           # /cover-letter/generate
│   └── interview.py              # /interview/questions, /interview/evaluate
│
├── services/                     # Business logic (one file per feature)
│   ├── extractor.py              # PDF/DOCX text extraction
│   ├── rewriter.py               # Resume rewriting logic
│   ├── matcher.py                # Semantic + keyword matching
│   ├── tailor.py                 # Resume tailoring logic
│   ├── cover_letter.py           # Cover letter generation
│   └── interview.py              # Interview Q&A generation + evaluation
│
├── prompts/                      # LangChain prompt templates
│   ├── rewrite_prompt.py
│   ├── match_prompt.py
│   ├── tailor_prompt.py
│   ├── cover_letter_prompt.py
│   └── interview_prompt.py
│
├── chains/                       # Original LangChain LCEL chains
│   ├── analysis_chain.py         # ATS analysis chain
│   ├── optimization_chain.py     # Resume optimization chain
│   └── chatbot_chain.py          # Chat chain
│
├── utils/
│   ├── preprocessing.py          # Text cleaning & chunking
│   ├── kb_retriever.py           # Knowledge base retrieval
│   └── pdf_generator.py          # Resume → PDF generator
│
└── knowledge_base/
    ├── resume_tips.json           # Resume writing tips (for RAG)
    └── role_keywords.json         # Role-specific keywords & guidance
```

---

## 🔗 All API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server health check |
| `GET` | `/models` | List supported AI providers |
| `POST` | `/extract` | Extract text from PDF/DOCX |
| `POST` | `/analyze` | ATS score + gap analysis |
| `POST` | `/optimize` | Resume optimization (original) |
| `POST` | `/chat` | Resume-aware AI chat |
| `POST` | `/resume/rewrite` | AI Resume Rewriter |
| `POST` | `/resume/match` | Deep JD matching |
| `POST` | `/resume/tailor` | Resume tailoring engine |
| `POST` | `/cover-letter/generate` | Cover letter generation |
| `POST` | `/interview/questions` | 25 interview questions |
| `POST` | `/interview/evaluate` | Answer evaluation |

---

## 🏗️ Architecture

```
Resume (PDF/DOCX)
     │
     ▼
[services/extractor.py]  ──► Plain Text
          │
          ├──── /analyze     → [chains/analysis_chain.py]    → Score + Skills
          ├──── /resume/rewrite  → [prompts/rewrite_prompt.py] → Rewritten Resume
          ├──── /resume/match   → [FAISS cosine similarity]   → Semantic Score
          │                      → [prompts/match_prompt.py]  → Deep Analysis
          ├──── /resume/tailor  → [prompts/tailor_prompt.py]  → Tailored Resume
          ├──── /cover-letter   → [prompts/cover_letter.py]   → Cover Letter
          ├──── /interview/q    → [prompts/interview_prompt]  → 25 Questions
          └──── /interview/eval → [prompts/interview_prompt]  → Evaluation + Score

[FAISS + FastEmbed] ← BAAI/bge-small-en-v1.5 embeddings (local, no API key needed)
[LLM Factory]       ← Gemini 2.5 Flash / GPT-4o-mini / DeepSeek V3.2
[LangChain LCEL]    ← Prompt | LLM | OutputParser chains
```

---

## ⚙️ Configuration

Edit `config.py` or `.env`:

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | Gemini API key (free tier available) |
| `OPENAI_API_KEY` | — | OpenAI API key (optional) |
| `HUGGINGFACE_API_KEY` | — | HuggingFace API key (free tier available) |
| `LLM_PROVIDER` | `gemini` | Default LLM: gemini \| openai \| huggingface |
| `TEMPERATURE` | `0.3` | LLM creativity (0=focused, 1=creative) |
| `TOP_K_RETRIEVAL` | `5` | RAG context chunks to retrieve |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **UI** | Streamlit 1.32+ |
| **API** | FastAPI + Uvicorn |
| **AI Orchestration** | LangChain (LCEL) |
| **LLMs** | Google Gemini 2.5 Flash / OpenAI GPT-4o-mini / HuggingFace DeepSeek |
| **Vector DB** | FAISS (CPU) |
| **Embeddings** | FastEmbed: BAAI/bge-small-en-v1.5 (local, no API key) |
| **PDF Read** | PyPDF + python-docx |
| **PDF Write** | fpdf2 |
| **Config** | python-dotenv |

---

## 📝 License

MIT License — Free to use, modify, and distribute.
