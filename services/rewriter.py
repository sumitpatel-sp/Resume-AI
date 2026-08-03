"""
services/rewriter.py — Resume Rewriting Service
================================================
Calls the LLM with the rewrite prompt and parses the result.
"""

import json
import re
import logging

from langchain_core.output_parsers import StrOutputParser

from prompts.rewrite_prompt import REWRITE_PROMPT

logger = logging.getLogger(__name__)


def rewrite_resume(llm, resume_text: str) -> dict:
    """
    Rewrite a resume using AI.

    Args:
        llm: LangChain LLM object (from llm_factory.get_llm)
        resume_text: plain text resume content

    Returns:
        dict with keys: original_resume, optimized_resume, changes
    """
    chain = REWRITE_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({"resume_text": resume_text})
    return _parse_json(raw, fallback={
        "original_resume": resume_text,
        "optimized_resume": resume_text,
        "changes": [{"original": "", "improved": "", "reason": "Parse error — try again"}],
    })


def _parse_json(raw: str, fallback: dict) -> dict:
    """Strip markdown fences and parse JSON, return fallback on failure."""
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
        logger.warning("JSON parse failed: %s", e)
        return fallback
