"""
prompts/interview_prompt.py — Interview Question Generator & Evaluator Prompts
===============================================================================
"""

from langchain_core.prompts import PromptTemplate

# ── Interview Question Generator ───────────────────────────────────────────────

QUESTIONS_TEMPLATE = """
You are a senior technical interviewer preparing for a candidate interview.

Generate realistic interview questions based on the resume and job description.

## Role: {role}
## Difficulty: {difficulty}

## Job Description:
{job_description}

## Candidate Resume:
{resume_text}

## Instructions:
Generate 25 interview questions across 5 categories.
For each question include:
- The question itself
- Why an interviewer would ask it (based on the resume/JD)
- Expected answer topics (key points the answer should cover)

Difficulty levels:
- easy: entry-level, conceptual, straightforward
- medium: application-focused, requires explanation
- hard: deep technical, system design, edge cases

Return ONLY valid JSON. No markdown fences.

{{
  "technical": [
    {{
      "question": "<question>",
      "why_asked": "<reason based on resume/JD>",
      "expected_topics": ["<topic1>", "<topic2>"]
    }}
  ],
  "behavioral": [
    {{
      "question": "<STAR-method behavioral question>",
      "why_asked": "<reason>",
      "expected_topics": ["<topic>"]
    }}
  ],
  "projects": [
    {{
      "question": "<question about specific project in resume>",
      "why_asked": "<reason>",
      "expected_topics": ["<topic>"]
    }}
  ],
  "coding": [
    {{
      "question": "<coding/algorithm question relevant to the role>",
      "why_asked": "<reason>",
      "expected_topics": ["<topic>"]
    }}
  ],
  "followups": [
    {{
      "question": "<follow-up or scenario-based question>",
      "why_asked": "<reason>",
      "expected_topics": ["<topic>"]
    }}
  ]
}}

Generate exactly 5 technical, 5 behavioral, 5 project-based, 5 coding, 5 follow-up questions.
Return JSON now:
"""

QUESTIONS_PROMPT = PromptTemplate(
    template=QUESTIONS_TEMPLATE,
    input_variables=["role", "difficulty", "job_description", "resume_text"],
)


# ── Interview Answer Evaluator ─────────────────────────────────────────────────

EVALUATE_TEMPLATE = """
You are an expert interview coach evaluating a candidate's answer.

## Interview Question:
{question}

## Candidate's Answer:
{candidate_answer}

## Candidate's Resume (for context):
{resume_text}

## Job Description (for context):
{job_description}

## Evaluation Criteria:
Score each dimension from 1 to 10:
- technical_accuracy: Is the answer technically correct?
- communication: Is the answer clear and well-structured?
- confidence: Does the answer sound confident and assertive?
- grammar: Is the language grammatically correct?
- completeness: Does the answer cover all important aspects?
- problem_solving: Does the answer show problem-solving ability?
- depth: Does the answer show depth of knowledge?

Return ONLY valid JSON. No markdown fences.

{{
  "overall_score": <weighted average of all scores, 0-100>,
  "technical_accuracy": <1-10>,
  "communication": <1-10>,
  "confidence": <1-10>,
  "grammar": <1-10>,
  "completeness": <1-10>,
  "problem_solving": <1-10>,
  "depth": <1-10>,
  "strengths": ["<what the candidate did well>"],
  "weaknesses": ["<what was missing or wrong>"],
  "better_answer": "<an improved version of the candidate's answer — same intent, better delivery>",
  "ideal_answer": "<a model answer an interviewer would love to hear>",
  "study_topics": ["<specific topics the candidate should study to improve>"]
}}

overall_score = round((technical_accuracy + communication + confidence + grammar + completeness + problem_solving + depth) / 7 * 10)
Provide at least 2 strengths, 2 weaknesses, and 3 study topics.
Return JSON now:
"""

EVALUATE_PROMPT = PromptTemplate(
    template=EVALUATE_TEMPLATE,
    input_variables=["question", "candidate_answer", "resume_text", "job_description"],
)
