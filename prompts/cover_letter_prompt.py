"""
prompts/cover_letter_prompt.py — Cover Letter Generation Prompt
===============================================================
"""

from langchain_core.prompts import PromptTemplate

COVER_LETTER_TEMPLATE = """
You are an expert career coach writing a cover letter for a job application.

Write a highly personalized, compelling cover letter using the candidate's actual resume and the job description.

## Inputs:
- Company: {company_name}
- Role: {role}
- Hiring Manager: {hiring_manager}
- Style: {style}
- Job Description: {job_description}
- Candidate Resume: {resume_text}

## Style Guide:
- formal: Traditional, polished, respectful professional tone
- friendly: Warm, approachable, personable but still professional
- startup: Energetic, innovative, show passion and flexibility
- corporate: Formal, results-focused, emphasizes ROI and leadership
- research: Academic tone, highlights analytical skills and research experience

## Rules:
1. Use ONLY real achievements from the resume — no hallucinations
2. Mention 2-3 specific matching skills from the resume
3. Reference 1-2 specific projects or achievements from the resume
4. Mention the company name and role naturally in the letter
5. If hiring_manager is provided, address them by name; otherwise use "Hiring Manager"
6. Keep it to ONE PAGE (max 350 words)
7. Make it sound human, not AI-generated

Return ONLY valid JSON. No markdown fences.

{{
  "cover_letter_markdown": "<full cover letter in Markdown format — use ## for sections if needed>",
  "cover_letter_text": "<plain text version of the cover letter>",
  "style_used": "{style}",
  "key_highlights": ["<3 main selling points used in the letter>"]
}}

Return JSON now:
"""

COVER_LETTER_PROMPT = PromptTemplate(
    template=COVER_LETTER_TEMPLATE,
    input_variables=[
        "company_name", "role", "hiring_manager",
        "style", "job_description", "resume_text",
    ],
)
