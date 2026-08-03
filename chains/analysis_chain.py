"""
chains/analysis_chain.py — Resume Analysis LangChain LCEL Chain

This chain:
  1. Takes resume text + retrieved JD context
  2. Sends to LLM with a structured analysis prompt
  3. Parses the JSON response into a Python dict

Returns a dict with keys:
  score, matching_skills, missing_skills,
  strengths, weaknesses, suggestions
"""

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models import BaseChatModel

from config import TEMPERATURE


# ─── Prompt Template ───────────────────────────────────────────────────────────

ANALYSIS_PROMPT_TEMPLATE = """
You are an expert HR consultant and ATS (Applicant Tracking System) specialist with 15+ years of experience reviewing resumes.

Your task is to analyze the candidate's resume against the job description and provide a thorough, honest evaluation.

## Detected Target Role:
{target_role}

## Resume Writing Guidance (from knowledge base):
Use this guidance to make your suggestions more specific and actionable:
{kb_guidance}

## Job Description Context (from RAG retrieval):
{jd_context}

## Full Job Description:
{job_description}

## Candidate's Resume:
{resume_text}

## CRITICAL RULES — you MUST follow all of these:
1. You MUST populate ALL 6 fields — never leave any array empty.
2. matching_skills: List EVERY skill, technology, or keyword found in BOTH the resume and JD. Minimum 3 items.
3. missing_skills: List skills/requirements from the JD that are absent or weak in the resume. Minimum 2 items.
   If the resume covers everything, still list nice-to-have or advanced skills from the JD.
4. strengths: Identify at least 3 concrete things the candidate does well for this specific role.
   Be specific — mention actual content from the resume (projects, skills, experience).
5. weaknesses: Identify at least 2 areas where the candidate falls short for this role.
   Be constructive and honest — no candidate is perfect.
6. suggestions: Give at least 3 specific, actionable improvements.
   Reference the Resume Writing Guidance above. Be concrete ("Add quantified metrics to your ML project bullets").
7. score: A realistic integer 0–100 reflecting the overall ATS match.

## Output format:
Return ONLY valid JSON with exactly these 6 keys. No markdown fences, no explanation, no extra text.

{{
  "score": <integer 0-100>,
  "matching_skills": ["at least 3 specific skills or keywords"],
  "missing_skills": ["at least 2 skills from the JD not in resume"],
  "strengths": ["at least 3 specific strengths based on actual resume content"],
  "weaknesses": ["at least 2 honest, constructive weaknesses"],
  "suggestions": ["at least 3 specific, actionable improvement tips"]
}}
"""

ANALYSIS_PROMPT = PromptTemplate(
    template=ANALYSIS_PROMPT_TEMPLATE,
    # Added kb_guidance and target_role as new input variables
    input_variables=["jd_context", "job_description", "resume_text", "kb_guidance", "target_role"],
)


# ─── Output Parser with Fallback ───────────────────────────────────────────────

# JsonOutputParser handles markdown code-fence stripping and JSON parsing.
_json_parser = JsonOutputParser()

REQUIRED_KEYS = [
    "score", "matching_skills", "missing_skills",
    "strengths", "weaknesses", "suggestions",
]


# Fallback messages shown in the UI when the LLM returns an empty array
_EMPTY_FALLBACKS = {
    "missing_skills":  ["No specific gaps identified — review the JD manually for any niche requirements."],
    "strengths":       ["The AI could not extract specific strengths. Try re-running the analysis."],
    "weaknesses":      ["The AI could not identify weaknesses. Try re-running with a more detailed job description."],
    "suggestions":     ["Re-run the analysis with a more detailed job description for actionable suggestions."],
    "matching_skills": ["No matching skills detected — ensure the resume and JD are in the same language/format."],
}


def _validate_and_fix(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Post-process the dict produced by JsonOutputParser:
      - Fill in any missing required keys with safe defaults
      - Replace empty lists with informative fallback messages
      - Clamp score to [0, 100] as an integer
      - Log a warning when fields come back empty (helps debug LLM behavior)
    """
    for key in REQUIRED_KEYS:
        if key not in data:
            data[key] = 0 if key == "score" else []

    # Replace empty list fields with helpful fallback text
    for key, fallback in _EMPTY_FALLBACKS.items():
        val = data.get(key, [])
        if isinstance(val, list) and len(val) == 0:
            logger.warning("Analysis chain: '%s' returned empty — using fallback message.", key)
            data[key] = fallback

    data["score"] = max(0, min(100, int(data.get("score", 0))))

    # Log the full result for server-side debugging
    logger.info(
        "Analysis result — score=%s | matching=%d | missing=%d | strengths=%d | weaknesses=%d | suggestions=%d",
        data["score"],
        len(data.get("matching_skills", [])),
        len(data.get("missing_skills", [])),
        len(data.get("strengths", [])),
        len(data.get("weaknesses", [])),
        len(data.get("suggestions", [])),
    )

    return data



def _parse_with_fallback(llm_message) -> Dict[str, Any]:
    """
    Run JsonOutputParser on the raw LLM message, then validate.
    Falls back to a structured error dict on any parsing failure.
    """
    try:
        data = _json_parser.invoke(llm_message)
        return _validate_and_fix(data)
    except Exception as e:
        raw = getattr(llm_message, "content", str(llm_message))
        return {
            "score": 0,
            "matching_skills": [],
            "missing_skills": [],
            "strengths": [],
            "weaknesses": [],
            "suggestions": [
                "Analysis parsing failed. Please try again.",
                f"Raw error: {str(e)}",
            ],
            "_parse_error": True,
            "_raw": raw[:500],
        }


# ─── Chain Builder ─────────────────────────────────────────────────────────────

def build_analysis_chain(llm: BaseChatModel):
    """
    Build the LCEL analysis chain.

    Chain: PromptTemplate | LLM | RunnableLambda(_parse_with_fallback)

    JsonOutputParser (inside _parse_with_fallback) handles:
      - Markdown code-fence stripping
      - JSON parsing
    RunnableLambda wraps the fallback + validation logic.

    Args:
        llm: A LangChain chat model instance (Gemini, OpenAI, or HuggingFace)

    Returns:
        A callable LCEL chain (RunnableSequence)
    """
    chain = ANALYSIS_PROMPT | llm | RunnableLambda(_parse_with_fallback)
    return chain.invoke
