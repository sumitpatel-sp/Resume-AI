"""
prompts/rewrite_prompt.py — Resume Rewriting Prompt
=====================================================
"""

from langchain_core.prompts import PromptTemplate

REWRITE_TEMPLATE = """
You are an expert resume writer with 15 years of experience.

Your task is to rewrite the candidate's resume to make it:
- ATS-friendly (Applicant Tracking System optimized)
- Achievement-oriented (results-driven bullets)
- Professional (strong action verbs, clear grammar)
- Impactful (quantified where possible WITHOUT making up numbers)

## STRICT RULES:
1. NEVER invent fake skills, companies, projects, certifications, or metrics
2. NEVER add experience the candidate does not have
3. Improve wording, grammar, structure, and clarity ONLY
4. Replace weak verbs (worked on, helped with, was responsible for) with strong ones
5. Convert passive voice to active voice
6. Add measurable impact ONLY if the original hints at it (e.g., "optimized queries" → "optimized SQL queries reducing load time by ~30%")
7. Improve the summary to be more targeted and impactful
8. Suggest better skills ordering (most relevant first)

## Original Resume:
{resume_text}

## Instructions:
Return ONLY valid JSON. No markdown fences, no extra text.

{{
  "original_resume": "<exact original resume text as provided>",
  "optimized_resume": "<full rewritten resume as plain text — use ALL CAPS section headers, • for bullets>",
  "changes": [
    {{
      "original": "<exact original bullet or sentence>",
      "improved": "<rewritten version>",
      "reason": "<why this change improves the resume>"
    }}
  ]
}}

Include at minimum 5 changes. Focus on bullets in Experience and Projects sections.
Return JSON now:
"""

REWRITE_PROMPT = PromptTemplate(
    template=REWRITE_TEMPLATE,
    input_variables=["resume_text"],
)
