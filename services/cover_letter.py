"""
services/cover_letter.py — Cover Letter Generation Service
===========================================================
"""

import json
import re
import logging

from langchain_core.output_parsers import StrOutputParser
from prompts.cover_letter_prompt import COVER_LETTER_PROMPT

logger = logging.getLogger(__name__)

# Valid styles the user can select
VALID_STYLES = {"formal", "friendly", "startup", "corporate", "research"}


def generate_cover_letter(
    llm,
    resume_text: str,
    job_description: str,
    company_name: str,
    role: str,
    style: str = "formal",
    hiring_manager: str = "Hiring Manager",
) -> dict:
    """
    Generate a personalized cover letter.

    Args:
        llm: LangChain LLM object
        resume_text: plain text resume
        job_description: job description text
        company_name: target company name
        role: target job role / title
        style: one of formal | friendly | startup | corporate | research
        hiring_manager: hiring manager name (optional)

    Returns:
        dict with cover_letter_markdown, cover_letter_text, style_used, key_highlights
    """
    # Validate style — fall back to "formal" if invalid
    if style not in VALID_STYLES:
        logger.warning("Unknown style '%s', defaulting to 'formal'", style)
        style = "formal"

    chain = COVER_LETTER_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "company_name": company_name,
        "role": role,
        "hiring_manager": hiring_manager or "Hiring Manager",
        "style": style,
        "job_description": job_description[:2000],
        "resume_text": resume_text[:2000],
    })

    return _parse_json(raw, fallback={
        "cover_letter_markdown": f"# Cover Letter\n\nDear Hiring Manager,\n\nI am applying for the {role} position at {company_name}...\n\n[Generation failed — please retry]",
        "cover_letter_text": "Cover letter generation failed. Please try again.",
        "style_used": style,
        "key_highlights": [],
    })


def _parse_json(raw: str, fallback: dict) -> dict:
    import json
    import re
    match = re.search(r"```(?:json)?(.*?)```", raw, re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    else:
        cleaned = raw.strip()
        start_idx = [i for i in [cleaned.find('{'), cleaned.find('[')] if i != -1]
        end_idx = [i for i in [cleaned.rfind('}'), cleaned.rfind(']')] if i != -1]
        if start_idx and end_idx:
            cleaned = cleaned[min(start_idx):max(end_idx)+1].strip()

    try:
        return json.loads(cleaned)
    except Exception as e:
        logger.warning("Cover Letter JSON parse failed: %s", e)
        return fallback
