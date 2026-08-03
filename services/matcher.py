"""
services/matcher.py — Resume vs JD Matching Service
=====================================================
Computes semantic similarity using FAISS + cosine similarity,
then calls LLM for deep analysis.
"""

import json
import re
import logging
import numpy as np

from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from prompts.match_prompt import MATCH_PROMPT
from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Cache the embedding model (loaded once per server process)
_embedding_model = None


def _get_embeddings():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    return _embedding_model


def compute_semantic_score(resume_text: str, jd_text: str) -> int:
    """
    Use FAISS + cosine similarity to compute a semantic match score (0-100).

    How it works:
      1. Embed both texts into vectors
      2. Compute cosine similarity between vectors
      3. Scale to 0-100
    """
    embeddings = _get_embeddings()

    # Get vector for each text
    resume_vec = np.array(embeddings.embed_query(resume_text[:2000]))
    jd_vec     = np.array(embeddings.embed_query(jd_text[:2000]))

    # Cosine similarity = dot product / (magnitude1 * magnitude2)
    dot_product = np.dot(resume_vec, jd_vec)
    magnitude   = np.linalg.norm(resume_vec) * np.linalg.norm(jd_vec)

    if magnitude == 0:
        return 0

    similarity = dot_product / magnitude
    # similarity is -1 to 1, scale to 0-100
    score = int(((similarity + 1) / 2) * 100)
    return max(0, min(100, score))


def match_resume(llm, resume_text: str, jd_text: str) -> dict:
    """
    Full resume vs JD match analysis.

    Args:
        llm: LangChain LLM object
        resume_text: plain text resume
        jd_text: job description text

    Returns:
        dict with overall_score, skills_match, missing_skills, etc.
    """
    # Step 1: Compute semantic score using embeddings
    semantic_score = compute_semantic_score(resume_text, jd_text)
    logger.info("Semantic score computed: %d", semantic_score)

    # Step 2: LLM deep analysis
    chain = MATCH_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "job_description": jd_text[:3000],
        "resume_text": resume_text[:2000],
        "semantic_score": semantic_score,
    })

    result = _parse_json(raw, fallback={
        "overall_score": semantic_score,
        "semantic_score": semantic_score,
        "keyword_score": 0,
        "skills_match": [],
        "missing_skills": [],
        "missing_technologies": [],
        "soft_skills_gap": [],
        "education_gap": "Could not analyze",
        "experience_gap": "Could not analyze",
        "projects_gap": "Could not analyze",
        "top_missing_keywords": [],
        "why_score_low": "Analysis failed — please try again",
        "section_scores": {},
        "improvements": ["Re-run analysis with a more detailed job description"],
    })

    # Make sure semantic_score from embeddings is preserved
    result["semantic_score"] = semantic_score
    return result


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
        logger.warning("Match JSON parse failed: %s", e)
        return fallback
