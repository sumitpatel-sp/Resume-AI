"""
chains/optimization_chain.py — Structured Resume Optimization Chain

This chain returns a JSON object with:
  - rewritten_bullets:     list of {original, optimized} dicts
  - keyword_suggestions:   list of keywords from JD to add
  - summary_suggestion:    how to improve the summary/objective
  - optimized_resume_text: full rewritten resume as plain text

Strict rules enforced in the prompt:
  - Do NOT invent fake skills, companies, metrics, or experience
  - Only improve wording, structure, clarity, and ATS alignment
"""

import json
import re
from typing import Dict, Any

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import BaseChatModel


# ─── Prompt Template ───────────────────────────────────────────────────────────

OPTIMIZATION_PROMPT_TEMPLATE = """
You are an expert resume writer and career coach.

Your task is to optimize the candidate's resume to better match the job description.

## Detected Target Role:
{target_role}

## Resume Writing Guidance (from knowledge base):
Apply this guidance when rewriting bullets and the full resume:
{kb_guidance}

## Job Description:
{job_description}

## Relevant Job Requirements (retrieved context):
{jd_context}

## Original Resume:
{resume_text}

## STRICT RULES — Read carefully before responding:
1. DO NOT invent fake skills, companies, internships, certifications, or achievements
2. DO NOT add fake metrics or numbers that are not in the original resume
3. Only improve wording, structure, clarity, and ATS keyword alignment
4. Use strong action verbs (e.g., Developed, Engineered, Implemented, Designed, Optimized)
5. Incorporate relevant keywords from the JD naturally — only if related to existing content
6. Keep bullets concise and results-oriented
7. If a section is already strong, keep it mostly as-is
8. The optimized_resume_text must be a clean plain-text version of the full resume
9. Apply the Resume Writing Guidance above when improving bullet phrasing

## What to return:
Return ONLY valid JSON — no markdown code fences, no explanation.

The JSON must have exactly these 4 keys:

{{
  "rewritten_bullets": [
    {{
      "original": "<exact original bullet point from resume>",
      "optimized": "<improved version — same facts, better wording>"
    }}
  ],
  "keyword_suggestions": [
    "<keyword or phrase from JD that is missing or underemphasized in the resume>"
  ],
  "summary_suggestion": "<one paragraph: how to improve or rewrite the resume summary/objective>",
  "optimized_resume_text": "<full rewritten resume as plain text with all sections>"
}}

For rewritten_bullets:
- Only include bullets from the Projects or Experience sections
- Extract the actual bullet lines from the resume (lines starting with -, *, or •)
- If no clear bullets exist, take the most important 3–5 sentence fragments from those sections
- Keep the same facts — only improve the language
- Apply the bullet writing tips from the knowledge base guidance above

For keyword_suggestions:
- List 5–10 specific keywords/phrases from the job description
- These should be terms that are relevant to the resume but missing or underrepresented

For summary_suggestion:
- If the resume has a Summary or Objective section, suggest a rewritten version
- If it does not, suggest a new 2–3 sentence professional summary based on the resume

For optimized_resume_text:
- Rewrite the full resume content as clean plain text
- Use ALL CAPS section headers (e.g., SUMMARY, EXPERIENCE, EDUCATION, SKILLS, PROJECTS)
- Do not add fake experience — only improve what is already there

Return the JSON now:
"""

OPTIMIZATION_PROMPT = PromptTemplate(
    template=OPTIMIZATION_PROMPT_TEMPLATE,
    # Added kb_guidance and target_role as new input variables
    input_variables=["job_description", "jd_context", "resume_text", "kb_guidance", "target_role"],
)


# ─── JSON Parser with Fallback ─────────────────────────────────────────────────

def _parse_optimization_output(raw_text: str) -> Dict[str, Any]:
    """
    Parse the LLM's raw string output into a structured dict.
    Handles common issues like markdown code fences around JSON.
    Falls back gracefully if parsing fails.
    """
    # Strip markdown code fences if present (```json ... ``` or ``` ... ```)
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # If JSON parsing fails, return a safe fallback with the raw text
        return {
            "rewritten_bullets": [],
            "keyword_suggestions": [],
            "summary_suggestion": "Could not parse structured output. See full optimized resume below.",
            "optimized_resume_text": raw_text,
            "_parse_error": True,
        }

    # Ensure all required keys exist with safe defaults
    data.setdefault("rewritten_bullets", [])
    data.setdefault("keyword_suggestions", [])
    data.setdefault("summary_suggestion", "")
    data.setdefault("optimized_resume_text", "")

    # Make sure rewritten_bullets is a list of dicts with original + optimized keys
    safe_bullets = []
    for b in data["rewritten_bullets"]:
        if isinstance(b, dict):
            safe_bullets.append({
                "original":  b.get("original", ""),
                "optimized": b.get("optimized", ""),
            })
    data["rewritten_bullets"] = safe_bullets

    # Make sure keyword_suggestions is a list of strings
    if not isinstance(data["keyword_suggestions"], list):
        data["keyword_suggestions"] = []

    return data


# ─── Chain Builder ─────────────────────────────────────────────────────────────

def build_optimization_chain(llm: BaseChatModel):
    """
    Build and return the optimization chain function.

    Chain: PromptTemplate | LLM | StrOutputParser | JSON parser

    Args:
        llm: A LangChain chat model instance (Gemini, OpenAI, or HuggingFace)

    Returns:
        A callable that accepts a dict with keys:
            job_description, jd_context, resume_text
        and returns the structured optimization result dict.
    """
    # LCEL chain: prompt → LLM → raw string
    chain = OPTIMIZATION_PROMPT | llm | StrOutputParser()

    def run_optimization(inputs: Dict[str, str]) -> Dict[str, Any]:
        """Execute the chain and parse the result into structured JSON."""
        raw = chain.invoke(inputs)
        return _parse_optimization_output(raw)

    return run_optimization
