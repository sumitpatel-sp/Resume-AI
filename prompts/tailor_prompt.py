"""
prompts/tailor_prompt.py — Resume Tailoring Prompt
===================================================
"""

from langchain_core.prompts import PromptTemplate

TAILOR_TEMPLATE = """
You are an expert resume writer and career coach specializing in tailoring resumes for specific jobs.

Tailor the resume to match the job description as closely as possible.

## Job Description:
{job_description}

## Original Resume:
{resume_text}

## STRICT RULES:
1. NEVER invent fake companies, projects, internships, or certifications
2. NEVER add skills or technologies the candidate does not have
3. NEVER fabricate metrics or achievements
4. You MAY reorder skills to match JD priority
5. You MAY rewrite bullets to highlight JD-relevant aspects of EXISTING experience
6. You MAY improve wording, grammar, and structure
7. You MAY optimize the summary to target this specific role
8. Highlight technologies already in the resume that match the JD
9. Keep the resume to one page if possible (be concise)

## What to return:
Return ONLY valid JSON. No markdown fences.

{{
  "original_resume": "<the original resume text>",
  "tailored_resume": "<fully tailored resume as plain text — ALL CAPS section headers, • for bullets>",
  "changes": [
    {{
      "section": "<which section was changed: Summary/Skills/Experience/Projects>",
      "original": "<original text snippet>",
      "tailored": "<new tailored version>",
      "reason": "<why this change improves JD match>"
    }}
  ],
  "score_before": <estimated ATS match score before tailoring, 0-100>,
  "score_after": <estimated ATS match score after tailoring, 0-100>
}}

Provide at least 5 meaningful changes.
Return JSON now:
"""

TAILOR_PROMPT = PromptTemplate(
    template=TAILOR_TEMPLATE,
    input_variables=["job_description", "resume_text"],
)
