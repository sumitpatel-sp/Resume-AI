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

from typing import Any, Dict

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models import BaseChatModel

from config import TEMPERATURE


# ─── Prompt Template ───────────────────────────────────────────────────────────

ANALYSIS_PROMPT_TEMPLATE = """
You are an expert HR consultant and ATS (Applicant Tracking System) specialist with 15+ years of experience reviewing resumes.

Your task is to analyze the candidate's resume against the job description and retrieved context.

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

## Instructions:
Perform a detailed analysis and return your evaluation in STRICT JSON format (no extra text, no markdown code blocks).

Evaluate across these dimensions:
1. **Match Score**: Overall fit percentage (0–100). Be realistic and precise.
2. **Matching Skills**: Skills/keywords present in both resume and JD
3. **Missing Skills**: Important JD requirements NOT found in resume
4. **Strengths**: What the candidate does well relative to this role
5. **Weaknesses**: Areas where the candidate falls short for this role
6. **Suggestions**: Specific, actionable improvements the candidate should make.
   Use the Resume Writing Guidance above to make suggestions concrete and useful.

Return ONLY this JSON (no code fences, no explanation):
{{
  "score": <integer 0-100>,
  "matching_skills": ["skill1", "skill2", ...],
  "missing_skills": ["skill1", "skill2", ...],
  "strengths": ["strength1", "strength2", ...],
  "weaknesses": ["weakness1", "weakness2", ...],
  "suggestions": ["suggestion1", "suggestion2", ...]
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


def _validate_and_fix(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Post-process the dict produced by JsonOutputParser:
      - Fill in any missing required keys with safe defaults
      - Clamp score to [0, 100] as an integer
    """
    for key in REQUIRED_KEYS:
        if key not in data:
            data[key] = 0 if key == "score" else []

    data["score"] = max(0, min(100, int(data.get("score", 0))))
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
