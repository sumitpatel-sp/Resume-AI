"""
main.py — FastAPI Backend: AI Resume Analyzer & Career Suite
=============================================================

WHAT THIS FILE DOES:
  This is the server entry point. It:
    1. Creates the FastAPI app
    2. Registers all route groups (routers)
    3. Keeps the original 6 endpoints (health, models, extract, analyze, optimize, chat)
    4. Adds 6 new endpoints via routers (rewrite, match, tailor, cover-letter, interview)

HOW TO RUN:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload

VISIT DOCS:
  http://localhost:8000/docs   ← interactive API docs (great to show interviewers!)

ARCHITECTURE:
  main.py              ← App creation + original endpoints
  routers/resume.py    ← /resume/rewrite, /resume/match, /resume/tailor
  routers/cover_letter ← /cover-letter/generate
  routers/interview.py ← /interview/questions, /interview/evaluate
  services/            ← Business logic (one file per feature)
  prompts/             ← LangChain prompt templates (one file per feature)
"""

# ── Standard library ──────────────────────────────────────────────────────────
from typing import Any, Dict, List, Optional

# ── FastAPI ───────────────────────────────────────────────────────────────────
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Config & helpers ──────────────────────────────────────────────────────────
from config import (
    GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY,
    DEFAULT_LLM_PROVIDER,
    GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL,
    TOP_K_RETRIEVAL, APP_VERSION,
    API_HOST, API_PORT, API_RELOAD,
)
from llm_factory import get_llm
from rag_pipeline import build_faiss_index, retrieve_context
from utils.preprocessing import clean_text, truncate_text
from utils.kb_retriever import get_kb_guidance
from chains.analysis_chain import build_analysis_chain
from chains.optimization_chain import build_optimization_chain
from chains.chatbot_chain import ask_resume_question

# ── New feature routers ────────────────────────────────────────────────────────
from routers.resume import router as resume_router
from routers.cover_letter import router as cover_letter_router
from routers.interview import router as interview_router


# ==============================================================================
# CREATE THE FASTAPI APP
# ==============================================================================

app = FastAPI(
    title="AI Resume Analyzer & Career Suite",
    description=(
        "A full-stack AI career tool. Analyze, rewrite, match, tailor resumes, "
        "generate cover letters, and prepare for interviews. "
        "Supports Gemini, OpenAI, and HuggingFace LLMs."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow requests from any origin (Streamlit → FastAPI communication)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register new feature routers ───────────────────────────────────────────────
app.include_router(resume_router)
app.include_router(cover_letter_router)
app.include_router(interview_router)


# ==============================================================================
# HELPER FUNCTIONS (shared by the original endpoints below)
# ==============================================================================

def get_provider_and_key(provider: Optional[str], api_key: Optional[str]):
    """Resolve provider + API key from request or .env defaults."""
    provider = (provider or DEFAULT_LLM_PROVIDER).lower().strip()
    if not api_key:
        if provider == "gemini":       api_key = GOOGLE_API_KEY
        elif provider == "openai":     api_key = OPENAI_API_KEY
        elif provider == "huggingface": api_key = HUGGINGFACE_API_KEY
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail=f"No API key for '{provider}'. Add it to .env or pass in the request.",
        )
    return provider, api_key


async def extract_text_from_file(file: UploadFile) -> str:
    """Extract plain text from a PDF or DOCX resume file."""
    # Delegate to the centralized extractor service
    from services.extractor import extract_text
    return await extract_text(file)


def get_model_name(provider: str) -> str:
    return {"gemini": GEMINI_MODEL, "openai": OPENAI_MODEL}.get(provider, HUGGINGFACE_MODEL)


# ==============================================================================
# PYDANTIC SCHEMAS (for original endpoints)
# ==============================================================================

class ChatMessage(BaseModel):
    role: str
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
    target_role: str = ""
    retrieved_guidance: List[str] = []
    provider_used: str
    model_used: str


class OptimizeResponse(BaseModel):
    rewritten_bullets: List[Dict[str, str]]
    keyword_suggestions: List[str]
    summary_suggestion: str
    optimized_resume_text: str
    target_role: str = ""
    retrieved_guidance: List[str] = []
    provider_used: str
    model_used: str


class ChatResponse(BaseModel):
    answer: str
    provider_used: str
    model_used: str


# ==============================================================================
# ORIGINAL ENDPOINTS (kept unchanged)
# ==============================================================================

@app.get("/health", tags=["System"])
def health_check():
    """Server health check — returns OK if running."""
    return {
        "status": "ok",
        "version": APP_VERSION,
        "default_provider": DEFAULT_LLM_PROVIDER,
    }


@app.get("/models", tags=["System"])
def list_models():
    """Lists all supported AI providers and their model names."""
    return {
        "providers": {
            "gemini":      {"model": GEMINI_MODEL,      "env_key": "GOOGLE_API_KEY",      "free_tier": True},
            "openai":      {"model": OPENAI_MODEL,      "env_key": "OPENAI_API_KEY",      "free_tier": False},
            "huggingface": {"model": HUGGINGFACE_MODEL, "env_key": "HUGGINGFACE_API_KEY", "free_tier": True},
        },
        "default": DEFAULT_LLM_PROVIDER,
    }


@app.post("/extract", tags=["Resume"])
async def extract_resume_text(
    resume_file: UploadFile = File(..., description="The resume file (PDF or DOCX)"),
):
    """Extract plain text from an uploaded resume file."""
    try:
        text = await extract_text_from_file(resume_file)
        return {"text": text.strip()}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {e}")


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Resume"])
async def analyze_resume(
    resume_file: UploadFile = File(...),
    job_description: str    = Form(...),
    provider: Optional[str] = Form(None),
    api_key: Optional[str]  = Form(None),
    top_k: int              = Form(TOP_K_RETRIEVAL),
):
    """
    Analyze a resume against a job description.
    Returns: ATS match score, matching/missing skills, strengths, weaknesses, suggestions.
    """
    try:
        provider, api_key = get_provider_and_key(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = await extract_text_from_file(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        faiss_index = build_faiss_index(job_description)
        jd_context  = retrieve_context(faiss_index, resume_text, k=top_k)

        kb_info = get_kb_guidance(job_description)

        analysis_fn = build_analysis_chain(llm)
        result = analysis_fn({
            "jd_context":      jd_context,
            "job_description": job_description[:3000],
            "resume_text":     resume_text,
            "kb_guidance":     kb_info["kb_context_str"],
            "target_role":     kb_info["target_role"],
        })

        return AnalyzeResponse(
            **result,
            target_role        = kb_info["target_role"],
            retrieved_guidance = kb_info["retrieved_guidance"],
            provider_used      = provider,
            model_used         = get_model_name(provider),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@app.post("/optimize", response_model=OptimizeResponse, tags=["Resume"])
async def optimize_resume(
    resume_file: UploadFile = File(...),
    job_description: str    = Form(...),
    provider: Optional[str] = Form(None),
    api_key: Optional[str]  = Form(None),
    top_k: int              = Form(TOP_K_RETRIEVAL),
):
    """
    Optimize a resume to better match a job description.
    Returns: rewritten bullets, keyword suggestions, summary suggestion, full optimized resume text.
    """
    try:
        provider, api_key = get_provider_and_key(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = await extract_text_from_file(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        faiss_index = build_faiss_index(job_description)
        jd_context  = retrieve_context(faiss_index, resume_text, k=top_k)

        kb_info = get_kb_guidance(job_description)

        optimize_fn = build_optimization_chain(llm)
        result = optimize_fn({
            "job_description": job_description[:3000],
            "jd_context":      jd_context,
            "resume_text":     resume_text,
            "kb_guidance":     kb_info["kb_context_str"],
            "target_role":     kb_info["target_role"],
        })

        return OptimizeResponse(
            rewritten_bullets     = result.get("rewritten_bullets", []),
            keyword_suggestions   = result.get("keyword_suggestions", []),
            summary_suggestion    = result.get("summary_suggestion", ""),
            optimized_resume_text = result.get("optimized_resume_text", ""),
            target_role           = kb_info["target_role"],
            retrieved_guidance    = kb_info["retrieved_guidance"],
            provider_used         = provider,
            model_used            = get_model_name(provider),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {e}")


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_with_resume(request: ChatRequest):
    """
    Chat with AI about your resume.
    Maintains conversation history, context-aware answers.
    """
    try:
        provider, api_key = get_provider_and_key(request.provider, request.api_key)
        llm = get_llm(provider, api_key)

        recent_messages = (request.history or [])[-6:]
        history_text = "\n".join(
            f"{'User' if m.role == 'user' else 'AI'}: {m.content}"
            for m in recent_messages
        )

        answer = ask_resume_question(
            llm=llm,
            resume_text=request.resume_text,
            rag_pipeline=(build_faiss_index, retrieve_context),
            user_query=request.message,
            history=history_text,
        )

        return ChatResponse(
            answer        = answer,
            provider_used = provider,
            model_used    = get_model_name(provider),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}")


# ==============================================================================
# RUN THE SERVER
# ==============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=API_RELOAD)
