"""
routers/cover_letter.py — Cover Letter Generation Endpoint
===========================================================

Endpoint:
  POST /cover-letter/generate
"""

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from llm_factory import get_llm
from services.extractor import extract_text
from services.cover_letter import generate_cover_letter, VALID_STYLES
from utils.preprocessing import clean_text, truncate_text
from config import DEFAULT_LLM_PROVIDER, GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY, GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL

router = APIRouter(prefix="/cover-letter", tags=["Cover Letter"])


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


@router.post("/generate", tags=["Cover Letter"])
async def generate_cover_letter_endpoint(
    resume_file:     UploadFile = File(..., description="PDF or DOCX resume"),
    job_description: str        = Form(..., description="Full job description"),
    company_name:    str        = Form(..., description="Target company name"),
    role:            str        = Form(..., description="Target job role / title"),
    style:           str        = Form("formal", description="formal | friendly | startup | corporate | research"),
    hiring_manager:  str        = Form("Hiring Manager", description="Hiring manager name (optional)"),
    provider: Optional[str]     = Form(None),
    api_key: Optional[str]      = Form(None),
):
    """
    AI Cover Letter Generator

    Generates a personalized, professional cover letter based on the resume and job description.

    Style options:
    - **formal**: Traditional professional tone
    - **friendly**: Warm and approachable
    - **startup**: Energetic, passionate, innovative
    - **corporate**: Results-focused, leadership-oriented
    - **research**: Academic, analytical, research-focused

    Returns: cover_letter_markdown, cover_letter_text, style_used, key_highlights
    """
    try:
        provider, api_key = _resolve_provider(provider, api_key)
        llm = get_llm(provider, api_key)

        resume_text = await extract_text(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1200)

        result = generate_cover_letter(
            llm=llm,
            resume_text=resume_text,
            job_description=job_description,
            company_name=company_name,
            role=role,
            style=style,
            hiring_manager=hiring_manager,
        )

        return {
            **result,
            "provider_used": provider,
            "model_used": _model_name(provider),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cover letter generation failed: {e}")
