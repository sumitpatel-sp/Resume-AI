"""
config.py — All Settings for the AI Resume Analyzer
=====================================================

This is the ONE place where all settings live.
If you want to change the AI model, the server port, or the API keys —
you only need to look here. Nothing else needs to change.

HOW .env WORKS:
  We use a file called .env (in the project root) to store secret keys.
  The line `load_dotenv()` reads that file automatically.
  Variables in .env override any defaults set here.

  Example .env file:
    GOOGLE_API_KEY=your_key_here
    LLM_PROVIDER=gemini
"""

import os
from dotenv import load_dotenv

# Read the .env file and load its values into environment variables
load_dotenv()


# ── API Keys (loaded from .env file — never hardcode secrets in code!) ─────────
GOOGLE_API_KEY      = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")

# Which AI provider to use by default (can be changed in .env)
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")


# ── AI Model Names ─────────────────────────────────────────────────────────────
GEMINI_MODEL      = "gemini-2.5-flash"           # Google's free-tier fast model
OPENAI_MODEL      = "gpt-4o-mini"                # OpenAI's affordable model
HUGGINGFACE_MODEL = "deepseek-ai/DeepSeek-V3.2"  # HuggingFace hosted model

# How "creative" the AI should be (0 = consistent, 1 = creative)
# We keep it low (0.3) so the AI gives reliable, focused answers
TEMPERATURE = 0.3

# Maximum number of tokens the AI can output in one response
MAX_OUTPUT_TOKENS = 4096


# ── Embedding Model (for FAISS vector search) ──────────────────────────────────
# This model converts text into vectors (lists of numbers) for semantic search.
# FastEmbed runs locally — no API key needed, very fast.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# How many chunks FAISS should return when searching
# (higher = more context, but more tokens sent to the AI)
TOP_K_RETRIEVAL = 5


# ── App Info ───────────────────────────────────────────────────────────────────
APP_TITLE   = "AI Resume Analyzer & Optimizer"
APP_ICON    = "🧠"
APP_VERSION = "1.0.0"


# ── FastAPI Server Settings ────────────────────────────────────────────────────
API_HOST   = os.getenv("API_HOST", "127.0.0.1")  # which network address to listen on
API_PORT   = int(os.getenv("API_PORT", "8000"))   # which port to run on
API_RELOAD = os.getenv("API_RELOAD", "True").lower() in ("true", "1", "t")  # auto-restart on code change

