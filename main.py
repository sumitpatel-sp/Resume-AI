"""
api.py — FastAPI backend for AI Resume Analyzer & Optimizer

Endpoints:
  POST /analyze          — Analyze resume vs job description
  POST /optimize         — Optimize resume text
  POST /chat             — Chat with resume (stateless, pass history in body)
  GET  /health           — Health check
  GET  /models           — List supported models/providers

Run with:
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

import traceback
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import (
    GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY,
    DEFAULT_LLM_PROVIDER,
    GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL,
    TOP_K_RETRIEVAL, APP_VERSION,
)
from llm_factory import get_llm
from rag_pipeline import build_faiss_index, retrieve_context
from utils.preprocessing import clean_text, truncate_text
from chains.analysis_chain import build_analysis_chain
from chains.optimization_chain import build_optimization_chain
from chains.chatbot_chain import ask_resume_question


# ══════════════════════════════════════════════════════════════════════════════
# APP INIT
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="AI Resume Analyzer & Optimizer API",
    description=(
        "RAG-powered resume analysis, optimization, and chat. "
        "Supports Gemini, OpenAI, and HuggingFace backends."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins (tighten this in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_provider_and_key(
    provider: Optional[str],
    api_key: Optional[str],
) -> tuple[str, str]:
    """
    Resolve which provider and API key to use.
    Falls back to .env defaults if not supplied in request.
    """
    provider = (provider or DEFAULT_LLM_PROVIDER).lower().strip()

    if not api_key:
        if provider == "gemini":
            api_key = GOOGLE_API_KEY
        elif provider == "openai":
            api_key = OPENAI_API_KEY
        elif provider == "huggingface":
            api_key = HUGGINGFACE_API_KEY

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail=f"No API key found for provider '{provider}'. "
                   "Pass it in the request or set it in .env.",
        )

    return provider, api_key


def _extract_resume_text(file: UploadFile) -> str:
    """Save upload to temp file and extract text."""
    import tempfile, os
    from pathlib import Path
    from langchain_community.document_loaders import PyPDFLoader

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Use PDF or DOCX.",
        )

    contents = file.file.read()

    if suffix == ".pdf":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        os.unlink(tmp_path)
        text = "\n\n".join(d.page_content for d in docs)

    elif suffix == ".docx":
        import io
        import docx
        doc = docx.Document(io.BytesIO(contents))
        text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())

    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from the uploaded file.")

    return text


# ══════════════════════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class ChatMessage(BaseModel):
    role: str       # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    resume_text: str
    job_description: Optional[str] = ""
    message: str
    history: Optional[List[ChatMessage]] = []
    provider: Optional[str] = None
    api_key: Optional[str] = None
    top_k: Optional[int] = TOP_K_RETRIEVAL


class AnalyzeResponse(BaseModel):
    score: int
    matching_skills: List[str]
    missing_skills: List[str]
    strengths: List[str]
    weaknesses: List[str]
    suggestions: List[str]
    provider_used: str
    model_used: str


class OptimizeResponse(BaseModel):
    optimized_resume: str
    provider_used: str
    model_used: str


class ChatResponse(BaseModel):
    answer: str
    provider_used: str
    model_used: str


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["System"])
def health_check():
    """Check if the API is running."""
    return {
        "status": "ok",
        "version": APP_VERSION,
        "default_provider": DEFAULT_LLM_PROVIDER,
    }


@app.get("/models", tags=["System"])
def list_models():
    """List supported LLM providers and their models."""
    return {
        "providers": {
            "gemini": {
                "model": GEMINI_MODEL,
                "key_env": "GOOGLE_API_KEY",
                "free_tier": True,
            },
            "openai": {
                "model": OPENAI_MODEL,
                "key_env": "OPENAI_API_KEY",
                "free_tier": False,
            },
            "huggingface": {
                "model": HUGGINGFACE_MODEL,
                "key_env": "HUGGINGFACE_API_KEY",
                "free_tier": True,
            },
        },
        "default": DEFAULT_LLM_PROVIDER,
    }


# ── EXTRACT ───────────────────────────────────────────────────────────────────

@app.post("/extract", tags=["Resume"])
async def extract_resume_text(
    resume_file: UploadFile = File(..., description="PDF or DOCX resume"),
):
    """
    Extract plain text from a resume file (PDF or DOCX).

    Used by the chat tab to get resume text before chatting.
    """
    try:
        text = _extract_resume_text(resume_file)
        return {"text": text.strip()}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


# ── ANALYZE ───────────────────────────────────────────────────────────────────

@app.post("/analyze", response_model=AnalyzeResponse, tags=["Resume"])
async def analyze_resume(
    resume_file: UploadFile = File(..., description="PDF or DOCX resume"),
    job_description: str     = Form(..., description="Full job description text"),
    provider: Optional[str]  = Form(None, description="gemini | openai | huggingface"),
    api_key: Optional[str]   = Form(None, description="API key (falls back to .env)"),
    top_k: int               = Form(TOP_K_RETRIEVAL, description="RAG top-k chunks"),
):
    """
    Analyze a resume against a job description.

    Returns a match score, matching/missing skills, strengths,
    weaknesses, and actionable suggestions.
    """
    try:
        provider, api_key = _resolve_provider_and_key(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = _extract_resume_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        faiss_index = build_faiss_index(job_description)
        jd_context  = retrieve_context(faiss_index, resume_text, k=top_k)

        analysis_fn = build_analysis_chain(llm)
        result = analysis_fn({
            "jd_context":      jd_context,
            "job_description": job_description[:3000],
            "resume_text":     resume_text,
        })

        model_name = GEMINI_MODEL if provider == "gemini" \
                     else OPENAI_MODEL if provider == "openai" \
                     else HUGGINGFACE_MODEL

        return AnalyzeResponse(
            **result,
            provider_used=provider,
            model_used=model_name,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


# ── OPTIMIZE ──────────────────────────────────────────────────────────────────

@app.post("/optimize", response_model=OptimizeResponse, tags=["Resume"])
async def optimize_resume(
    resume_file: UploadFile      = File(..., description="PDF or DOCX resume"),
    job_description: str         = Form(..., description="Full job description text"),
    instructions: Optional[str]  = Form("Make the resume ATS-friendly with strong action verbs and relevant keywords."),
    provider: Optional[str]      = Form(None),
    api_key: Optional[str]       = Form(None),
    top_k: int                   = Form(TOP_K_RETRIEVAL),
):
    """
    Rewrite and optimize a resume for a target job description.

    Returns the fully rewritten resume as plain text.
    """
    try:
        provider, api_key = _resolve_provider_and_key(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = _extract_resume_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        faiss_index = build_faiss_index(job_description)
        jd_context  = retrieve_context(faiss_index, resume_text, k=top_k)

        optimize_fn = build_optimization_chain(llm)
        optimized = optimize_fn({
            "job_description":   job_description[:3000],
            "jd_context":        jd_context,
            "resume_text":       resume_text,
            "user_instructions": instructions or "Make ATS-friendly.",
        })

        model_name = GEMINI_MODEL if provider == "gemini" \
                     else OPENAI_MODEL if provider == "openai" \
                     else HUGGINGFACE_MODEL

        return OptimizeResponse(
            optimized_resume=optimized,
            provider_used=provider,
            model_used=model_name,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


# ── CHAT ──────────────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_with_resume(request: ChatRequest):
    """
    Chat with a resume.

    Pass the full conversation history in `history` to maintain context.
    The API is stateless — the client is responsible for storing history.

    Example body:
    ```json
    {
      "resume_text": "John Doe, Software Engineer...",
      "job_description": "We are looking for...",
      "message": "What skills am I missing?",
      "history": [
        {"role": "user", "content": "What are my strengths?"},
        {"role": "assistant", "content": "Your strengths are..."}
      ],
      "provider": "gemini"
    }
    ```
    """
    try:
        provider, api_key = _resolve_provider_and_key(request.provider, request.api_key)
        llm = get_llm(provider, api_key)

        # Build history string from last 6 messages
        recent = (request.history or [])[-6:]
        history_text = "\n".join(
            f"{'User' if m.role == 'user' else 'AI'}: {m.content}"
            for m in recent
        )

        answer = ask_resume_question(
            llm=llm,
            resume_text=request.resume_text,
            rag_pipeline=(build_faiss_index, retrieve_context),
            user_query=request.message,
            history=history_text,
        )

        model_name = GEMINI_MODEL if provider == "gemini" \
                     else OPENAI_MODEL if provider == "openai" \
                     else HUGGINGFACE_MODEL

        return ChatResponse(
            answer=answer,
            provider_used=provider,
            model_used=model_name,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT, API_RELOAD

    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=API_RELOAD)
