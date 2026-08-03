"""
prompts/match_prompt.py — Resume vs JD Match Analysis Prompt
=============================================================
"""

from langchain_core.prompts import PromptTemplate

MATCH_TEMPLATE = """
You are an expert ATS (Applicant Tracking System) analyst.

Analyze how well the candidate's resume matches the job description.

## Job Description:
{job_description}

## Candidate Resume:
{resume_text}

## Semantic Similarity Score (from FAISS):
{semantic_score}

## Instructions:
Be thorough and honest. Return ONLY valid JSON. No markdown fences.

{{
  "overall_score": <integer 0-100, weighted average>,
  "semantic_score": <use the provided score above>,
  "keyword_score": <integer 0-100, how well keywords match>,
  "skills_match": ["<skill found in both resume and JD>"],
  "missing_skills": ["<skill in JD but NOT in resume>"],
  "missing_technologies": ["<specific tech tools/frameworks from JD not in resume>"],
  "soft_skills_gap": ["<soft skills mentioned in JD but absent in resume>"],
  "education_gap": "<explain if education requirements are met or not>",
  "experience_gap": "<explain years/domain gap if any>",
  "projects_gap": "<what type of projects are expected but missing>",
  "top_missing_keywords": ["<20 most important ATS keywords from JD missing in resume>"],
  "why_score_low": "<clear explanation of the main reasons for the score, or 'Score is good' if above 75>",
  "section_scores": {{
    "skills": <0-100>,
    "experience": <0-100>,
    "education": <0-100>,
    "projects": <0-100>,
    "summary": <0-100>
  }},
  "improvements": [
    "<specific actionable step to improve match score>"
  ]
}}

improvements must have at least 5 items.
top_missing_keywords must have exactly 20 items (or fewer if JD has fewer unique keywords).
Return JSON now:
"""

MATCH_PROMPT = PromptTemplate(
    template=MATCH_TEMPLATE,
    input_variables=["job_description", "resume_text", "semantic_score"],
)
