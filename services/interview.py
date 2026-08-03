"""
services/interview.py — Interview Question Generator + Evaluator Service
=========================================================================
"""

import json
import re
import logging

from langchain_core.output_parsers import StrOutputParser
from prompts.interview_prompt import QUESTIONS_PROMPT, EVALUATE_PROMPT

logger = logging.getLogger(__name__)

VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def generate_questions(
    llm,
    resume_text: str,
    job_description: str,
    role: str,
    difficulty: str = "medium",
) -> dict:
    """
    Generate 25 interview questions across 5 categories.

    Args:
        llm: LangChain LLM object
        resume_text: plain text resume
        job_description: job description text
        role: target job role
        difficulty: easy | medium | hard

    Returns:
        dict with technical, behavioral, projects, coding, followups lists
    """
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "medium"

    chain = QUESTIONS_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "role": role,
        "difficulty": difficulty,
        "job_description": job_description[:2000],
        "resume_text": resume_text[:2000],
    })

    return _parse_json(raw, fallback={
        "technical":  [{"question": "Tell me about your technical background.", "why_asked": "General", "expected_topics": []}],
        "behavioral": [{"question": "Tell me about yourself.", "why_asked": "General", "expected_topics": []}],
        "projects":   [{"question": "Describe your most impactful project.", "why_asked": "General", "expected_topics": []}],
        "coding":     [{"question": "Solve a coding problem of your choice.", "why_asked": "General", "expected_topics": []}],
        "followups":  [{"question": "Why are you interested in this role?", "why_asked": "General", "expected_topics": []}],
    })


def evaluate_answer(
    llm,
    question: str,
    candidate_answer: str,
    resume_text: str,
    job_description: str,
) -> dict:
    """
    Evaluate a candidate's answer to an interview question.

    Args:
        llm: LangChain LLM object
        question: the interview question asked
        candidate_answer: the candidate's response
        resume_text: plain text resume (for context)
        job_description: job description (for context)

    Returns:
        dict with scores, strengths, weaknesses, ideal_answer, study_topics
    """
    chain = EVALUATE_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "question": question,
        "candidate_answer": candidate_answer,
        "resume_text": resume_text[:1500],
        "job_description": job_description[:1500],
    })

    return _parse_json(raw, fallback={
        "overall_score": 0,
        "technical_accuracy": 0,
        "communication": 0,
        "confidence": 0,
        "grammar": 0,
        "completeness": 0,
        "problem_solving": 0,
        "depth": 0,
        "strengths": ["Could not evaluate — please retry"],
        "weaknesses": ["Could not evaluate — please retry"],
        "better_answer": "Evaluation failed. Please retry.",
        "ideal_answer": "Evaluation failed. Please retry.",
        "study_topics": [],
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
        logger.warning("Interview JSON parse failed: %s", e)
        return fallback
