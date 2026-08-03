"""
routers/resume.py — Resume Feature Endpoints
=============================================

Endpoints:
  POST /resume/rewrite  — AI Resume Rewriter
  POST /resume/match    — Resume vs JD Matching
  POST /resume/tailor   — Resume Tailoring Engine
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from llm_factory import get_llm
from services.extractor import extract_text
from services.rewriter import rewrite_resume
from services.matcher import match_resume
from services.tailor import tailor_resume
from utils.preprocessing import clean_text, truncate_text
from config import DEFAULT_LLM_PROVIDER, GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY

router = APIRouter(prefix="/resume", tags=["Resume"])


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _resolve_provider(provider: Optional[str], api_key: Optional[str]):
    """Resolve provider + API key. Falls back to .env defaults."""
    provider = (provider or DEFAULT_LLM_PROVIDER).lower().strip()
    if not api_key:
        key_map = {
            "gemini":      GOOGLE_API_KEY,
            "openai":      OPENAI_API_KEY,
            "huggingface": HUGGINGFACE_API_KEY,
        }
        api_key = key_map.get(provider, "")
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail=f"No API key for '{provider}'. Add it to .env or pass in the request.",
        )
    return provider, api_key


# ── Pydantic Models ──────────────────────────────────────────────────────────────

class ChangeItem(BaseModel):
    original: str
    improved: str
    reason: str


class RewriteResponse(BaseModel):
    original_resume: str
    optimized_resume: str
    changes: List[Dict[str, str]]
    provider_used: str
    model_used: str


class SectionScores(BaseModel):
    skills: int = 0
    experience: int = 0
    education: int = 0
    projects: int = 0
    summary: int = 0


class MatchResponse(BaseModel):
    overall_score: int
    semantic_score: int
    keyword_score: int
    skills_match: List[str]
    missing_skills: List[str]
    missing_technologies: List[str]
    soft_skills_gap: List[str]
    education_gap: str
    experience_gap: str
    projects_gap: str
    top_missing_keywords: List[str]
    why_score_low: str
    section_scores: Dict[str, Any]
    improvements: List[str]
    provider_used: str
    model_used: str


class TailorChangeItem(BaseModel):
    section: str
    original: str
    tailored: str
    reason: str


class TailorResponse(BaseModel):
    original_resume: str
    tailored_resume: str
    changes: List[Dict[str, str]]
    score_before: int
    score_after: int
    provider_used: str
    model_used: str


# ── Endpoints ───────────────────────────────────────────────────────────────────

@router.post("/rewrite", tags=["Resume"])
async def rewrite_endpoint(
    resume_file: UploadFile = File(..., description="PDF or DOCX resume"),
    provider: Optional[str] = Form(None, description="gemini | openai | huggingface"),
    api_key: Optional[str]  = Form(None, description="API key (optional if set in .env)"),
):
    """
    AI Resume Rewriter

    Rewrites every bullet point into an ATS-friendly, achievement-oriented format.
    Improves grammar, replaces passive voice, suggests stronger action verbs.
    NEVER invents fake experience or skills.

    Returns: original_resume, optimized_resume, changes (list of before/after/reason)
    """
    try:
        provider, api_key = _resolve_provider(provider, api_key)
        llm = get_llm(provider, api_key)

        # Extract and clean resume text
        resume_text = await extract_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        # Call the rewriter service
        result = rewrite_resume(llm, resume_text)

        return {
            **result,
            "provider_used": provider,
            "model_used": _model_name(provider),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rewrite failed: {e}")


@router.post("/match", tags=["Resume"])
async def match_endpoint(
    resume_file: UploadFile = File(..., description="PDF or DOCX resume"),
    job_description: str    = Form(..., description="Full job description text"),
    provider: Optional[str] = Form(None),
    api_key: Optional[str]  = Form(None),
):
    """
    Resume vs Job Description Matching

    Computes:
    - Semantic similarity score (using FAISS + cosine similarity)
    - Keyword match score
    - Section-wise scores (skills, experience, education, projects, summary)
    - Top 20 missing ATS keywords
    - Missing skills, technologies, soft skills
    - Prioritized improvement list

    Returns: comprehensive match analysis JSON
    """
    try:
        provider, api_key = _resolve_provider(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = await extract_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        result = match_resume(llm, resume_text, job_description)

        return {
            **result,
            "provider_used": provider,
            "model_used": _model_name(provider),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Match analysis failed: {e}")


@router.post("/tailor", tags=["Resume"])
async def tailor_endpoint(
    resume_file: UploadFile = File(..., description="PDF or DOCX resume"),
    job_description: str    = Form(..., description="Full job description text"),
    provider: Optional[str] = Form(None),
    api_key: Optional[str]  = Form(None),
):
    """
    AI Resume Tailoring Engine

    Tailors the resume specifically for the given job description:
    - Reorders skills by JD priority
    - Rewrites bullets to highlight JD-relevant achievements
    - Optimizes summary for this specific role
    - Shows match score before vs after tailoring

    NEVER invents fake experience, companies, or skills.

    Returns: original_resume, tailored_resume, changes, score_before, score_after
    """
    try:
        provider, api_key = _resolve_provider(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = await extract_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        result = tailor_resume(llm, resume_text, job_description)

        return {
            **result,
            "provider_used": provider,
            "model_used": _model_name(provider),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tailoring failed: {e}")


# ── Private ──────────────────────────────────────────────────────────────────────

def _model_name(provider: str) -> str:
    from config import GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL
    return {"gemini": GEMINI_MODEL, "openai": OPENAI_MODEL}.get(provider, HUGGINGFACE_MODEL)
