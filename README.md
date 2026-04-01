# 🧠 AI Resume Analyzer & Optimizer (RAG-Powered)

A production-ready, full-stack AI application that analyzes resumes against job descriptions, generates a match score, identifies skill gaps, and rewrites your resume using **LangChain LCEL + FAISS + Gemini/GPT-4**.

---

## ✨ Features

| Feature | Details |
|---|---|
| 📄 Resume Upload | PDF & DOCX support |
| 🧠 RAG Pipeline | FAISS + HuggingFace embeddings |
| 📊 Match Score | 0–100 ATS compatibility score |
| 🔍 Skills Analysis | Matching & missing skills |
| 💪 Strengths & Weaknesses | Per-job-role breakdown |
| 💡 Suggestions | Actionable improvement tips |
| ✨ Resume Rewriter | Full resume optimization |
| ⬇️ Download | Export optimized resume as .txt or .md |

---

## 🚀 Quick Start

### 1. Clone / Navigate to project
```bash
cd resume-screening
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API key
```bash
# Copy the example file
copy .env.example .env   # Windows
cp .env.example .env     # macOS/Linux

# Edit .env and add your key:
# GOOGLE_API_KEY=your_key_here   ← for Gemini (recommended, free tier)
# OPENAI_API_KEY=your_key_here   ← for OpenAI (optional)
```

**Get a free Gemini API key:** https://aistudio.google.com/

### 5. Run the app
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
resume-screening/
│
├── app.py                    # Streamlit UI (main entry point)
├── rag_pipeline.py           # FAISS index builder & retrieval
├── config.py                 # Centralized configuration
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
│
├── chains/
│   ├── analysis_chain.py     # LCEL resume analysis chain
│   └── optimization_chain.py # LCEL resume optimization chain
│
└── utils/
    ├── loader.py             # PDF & DOCX text extraction
    └── preprocessing.py      # Text cleaning & chunking
```

---

## ⚙️ Configuration

Edit `config.py` or your `.env` file:

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | Gemini API key |
| `OPENAI_API_KEY` | — | OpenAI API key (optional) |
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `TEMPERATURE` | `0.3` | LLM temperature |
| `CHUNK_SIZE` | `400` | JD chunk size (words) |
| `TOP_K_RETRIEVAL` | `5` | RAG top-k chunks |

---

## 🏗️ Architecture

```
Resume (PDF/DOCX)
     │
     ▼
[Document Loader] ──► [Text Cleaner]
                              │
Job Description               ▼
     │          ┌──────[Resume Text]──────────────────────┐
     ▼          │                                          │
[Chunker]       │                                          │
     │          │                                          │
     ▼          ▼                                          ▼
[HuggingFace Embeddings]                   [Analysis Chain (LCEL)]
     │                                            │
     ▼                                            ▼
[FAISS Vector Index] ──► [RAG Retrieval] ──► [JSON Output]
                                 │                  │
                                 ▼                  ▼
                   [Optimization Chain (LCEL)]  [Score, Skills,
                              │               Suggestions ...]
                              ▼
                   [Optimized Resume Text]
```

---

## 🔗 LangChain LCEL Chains

### Analysis Chain
```
PromptTemplate → Gemini/GPT-4 → JSON Parser
```
Returns: `{score, matching_skills, missing_skills, strengths, weaknesses, suggestions}`

### Optimization Chain
```
PromptTemplate → Gemini/GPT-4 → StrOutputParser
```
Returns: Full rewritten resume text

---

## 🛠️ Tech Stack

- **UI**: Streamlit 1.32+
- **LLM**: Google Gemini 1.5 Flash / OpenAI GPT-4o-mini
- **Orchestration**: LangChain (LCEL)
- **Vector DB**: FAISS (CPU)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
- **PDF**: pypdf
- **DOCX**: python-docx

---

## 📝 License

MIT License — Free to use and modify.
