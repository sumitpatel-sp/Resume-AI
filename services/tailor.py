"""
services/tailor.py — Resume Tailoring Service
==============================================
"""

import json
import re
import logging

from langchain_core.output_parsers import StrOutputParser
from prompts.tailor_prompt import TAILOR_PROMPT

logger = logging.getLogger(__name__)


def tailor_resume(llm, resume_text: str, jd_text: str) -> dict:
    """
    Tailor a resume to match a specific job description.

    Args:
        llm: LangChain LLM object
        resume_text: plain text resume
        jd_text: job description text

    Returns:
        dict with original_resume, tailored_resume, changes, score_before, score_after
    """
    chain = TAILOR_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "job_description": jd_text[:3000],
        "resume_text": resume_text[:2000],
    })

    return _parse_json(raw, fallback={
        "original_resume": resume_text,
        "tailored_resume": resume_text,
        "changes": [{"section": "N/A", "original": "", "tailored": "", "reason": "Parse error"}],
        "score_before": 0,
        "score_after": 0,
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
        logger.warning("Tailor JSON parse failed: %s", e)
        return fallback
