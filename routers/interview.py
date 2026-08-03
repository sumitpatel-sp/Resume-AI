"""
routers/interview.py — Interview Feature Endpoints
===================================================

Endpoints:
  POST /interview/questions  — Generate interview questions
  POST /interview/evaluate   — Evaluate a candidate's answer
"""

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from llm_factory import get_llm
from services.extractor import extract_text
from services.interview import generate_questions, evaluate_answer
from utils.preprocessing import clean_text, truncate_text
from config import DEFAULT_LLM_PROVIDER, GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY, GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL

router = APIRouter(prefix="/interview", tags=["Interview"])


def _resolve_provider(provider: Optional[str], api_key: Optional[str]):
    provider = (provider or DEFAULT_LLM_PROVIDER).lower().strip()
    if not api_key:
        key_map = {
            "gemini": GOOGLE_API_KEY,
            "openai": OPENAI_API_KEY,
            "huggingface": HUGGINGFACE_API_KEY,
        }
        api_key = key_map.get(provider, "")
    if not api_key:
        raise HTTPException(status_code=401, detail=f"No API key for '{provider}'.")
    return provider, api_key


def _model_name(provider: str) -> str:
    return {"gemini": GEMINI_MODEL, "openai": OPENAI_MODEL}.get(provider, HUGGINGFACE_MODEL)


# ── Interview Question Generator ────────────────────────────────────────────────

@router.post("/questions", tags=["Interview"])
async def questions_endpoint(
    resume_file:     UploadFile = File(..., description="PDF or DOCX resume"),
    job_description: str        = Form(..., description="Full job description"),
    role:            str        = Form(..., description="Target job role"),
    difficulty:      str        = Form("medium", description="easy | medium | hard"),
    provider: Optional[str]     = Form(None),
    api_key: Optional[str]      = Form(None),
):
    """
    AI Interview Question Generator

    Generates 25 targeted interview questions across 5 categories:
    - **Technical** (5): Role-specific technical questions
    - **Behavioral** (5): STAR-method situational questions
    - **Projects** (5): Questions about specific resume projects
    - **Coding** (5): Algorithm and coding questions
    - **Follow-ups** (5): Scenario and follow-up questions

    Each question includes:
    - The question itself
    - Why an interviewer would ask it
    - Expected answer topics

    Returns: { technical, behavioral, projects, coding, followups }
    """
    try:
        provider, api_key = _resolve_provider(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = await extract_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1200)

        result = generate_questions(
            llm=llm,
            resume_text=resume_text,
            job_description=job_description,
            role=role,
            difficulty=difficulty,
        )

        return {
            **result,
            "provider_used": provider,
            "model_used": _model_name(provider),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question generation failed: {e}")


# ── Interview Answer Evaluator ──────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    """Request body for evaluating an interview answer."""
    question: str
    candidate_answer: str
    resume_text: str
    job_description: str = ""
    provider: Optional[str] = None
    api_key: Optional[str] = None


@router.post("/evaluate", tags=["Interview"])
async def evaluate_endpoint(request: EvaluateRequest):
    """
    AI Interview Answer Evaluator

    Evaluates a candidate's answer on 7 dimensions (each scored 1-10):
    - Technical Accuracy
    - Communication
    - Confidence
    - Grammar
    - Completeness
    - Problem Solving
    - Depth

    Also provides:
    - Strengths and weaknesses of the answer
    - A better version of the candidate's answer
    - The ideal answer an interviewer would love
    - Topics to study for improvement

    Returns: { overall_score, dimension_scores, strengths, weaknesses, ideal_answer, study_topics }
    """
    try:
        provider, api_key = _resolve_provider(request.provider, request.api_key)
        llm = get_llm(provider, api_key)

        result = evaluate_answer(
            llm=llm,
            question=request.question,
            candidate_answer=request.candidate_answer,
            resume_text=request.resume_text[:1500],
            job_description=request.job_description[:1500],
        )

        return {
            **result,
            "provider_used": provider,
            "model_used": _model_name(provider),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")
