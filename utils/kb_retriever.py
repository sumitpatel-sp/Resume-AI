"""
utils/kb_retriever.py — Knowledge Base Guidance Retriever
==========================================================

WHAT DOES THIS FILE DO?
  Before we analyze or optimize a resume, we ask this module for "guidance".
  It does 3 simple things:

  1. DETECT ROLE — reads the job description and figures out what role it is
     (e.g., "Machine Learning Engineer", "Backend Developer")
     This is done by simple keyword matching — no ML needed.

  2. GET ROLE TIPS — opens role_keywords.json and gets role-specific advice
     (e.g., "mention PyTorch, FAISS, LangChain for ML Engineer roles")

  3. GET GENERAL TIPS — searches resume_tips.json using FAISS to find
     the most relevant resume writing tips for this job description

  All of this is combined into one dict that main.py passes to the LLM.

WHY DO WE CACHE?
  Building a FAISS index takes ~1-2 seconds the first time.
  After the first request, we save the index in memory (_kb_faiss_index).
  Every request after that reuses the cached index instantly.
"""

import json
import os
from typing import Any, Dict, List

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from config import EMBEDDING_MODEL

# ── File paths ────────────────────────────────────────────────────────────────
# Find the project root (one level up from this file, which is in utils/)
_PROJECT_ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RESUME_TIPS_PATH  = os.path.join(_PROJECT_ROOT, "knowledge_base", "resume_tips.json")
_ROLE_KEYWORDS_PATH = os.path.join(_PROJECT_ROOT, "knowledge_base", "role_keywords.json")

# ── Cache (built once on first call, reused after that) ───────────────────────
_kb_index = None   # FAISS index built from resume_tips.json
_role_data = {}    # parsed contents of role_keywords.json


def get_kb_guidance(jd_text: str, n_tips: int = 4) -> Dict[str, Any]:
    """
    The ONLY function you need to call from this module.

    Given a job description, returns a dict with:
      - target_role       : the detected role name (e.g. "Machine Learning Engineer")
      - retrieved_guidance: list of resume tips relevant to this job
      - role_keywords     : list of keywords to use in the resume for this role
      - kb_context_str    : a formatted string ready to paste into the LLM prompt

    Args:
      jd_text: the full job description text
      n_tips:  how many resume tips to retrieve from FAISS (default 4)
    """
    global _kb_index, _role_data

    # ── STEP 1: Load data (only on first call, then uses cache) ────────────────

    if _kb_index is None:
        # Load all resume tips from the JSON file
        with open(_RESUME_TIPS_PATH, "r", encoding="utf-8") as f:
            tips_data = json.load(f)
        tip_texts = [item["text"] for item in tips_data]

        # Build a FAISS index from the tips so we can search them semantically
        embedding_model = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
        _kb_index = FAISS.from_texts(tip_texts, embedding_model)

    if not _role_data:
        # Load the role keywords / guidance from JSON
        with open(_ROLE_KEYWORDS_PATH, "r", encoding="utf-8") as f:
            _role_data = json.load(f)

    # ── STEP 2: Detect the target role from the job description ────────────────
    # We simply count how many "signal words" from each role appear in the JD.
    # The role with the most matches wins. If nothing matches → "General / Unknown".

    jd_lower  = jd_text.lower()
    all_roles = _role_data.get("roles", {})

    best_role  = "General / Unknown"
    best_count = 0

    for role_name, role_info in all_roles.items():
        if role_name == "General / Unknown":
            continue  # skip the fallback role during detection

        signal_words = role_info.get("jd_signals", [])
        match_count  = sum(1 for word in signal_words if word in jd_lower)

        if match_count > best_count:
            best_count = match_count
            best_role  = role_name

    # ── STEP 3: Get role-specific keywords and guidance ─────────────────────────
    role_info      = all_roles.get(best_role, all_roles.get("General / Unknown", {}))
    role_keywords  = role_info.get("keywords", [])   # e.g. ["PyTorch", "FAISS", ...]
    role_guidance  = role_info.get("guidance", [])   # e.g. ["Mention model metrics...", ...]

    # ── STEP 4: Retrieve the most relevant resume tips using FAISS ──────────────
    # We search the resume tips index using the JD text as the query.
    # FAISS finds the tips that are most semantically similar to this job.
    matching_docs   = _kb_index.similarity_search(jd_text, k=n_tips)
    retrieved_tips  = [doc.page_content for doc in matching_docs]

    # ── STEP 5: Combine everything into one list and format as a string ─────────
    all_guidance = retrieved_tips + role_guidance

    # This is the string we inject directly into the LLM prompt
    kb_context_str = "\n".join(f"- {tip}" for tip in all_guidance)

    # ── Return everything main.py needs ────────────────────────────────────────
    return {
        "target_role":       best_role,
        "retrieved_guidance": all_guidance,
        "role_keywords":     role_keywords,
        "kb_context_str":    kb_context_str,
    }

