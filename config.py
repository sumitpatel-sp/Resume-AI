"""
config.py — Central configuration for AI Resume Analyzer & Optimizer
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── LLM Configuration ─────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")

# Default LLM provider: "gemini" or "openai"
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

# Gemini model
GEMINI_MODEL = "gemini-2.5-flash"

# OpenAI model
OPENAI_MODEL = "gpt-4o-mini"

# HuggingFace model
HUGGINGFACE_MODEL = "deepseek-ai/DeepSeek-V3.2"

# LLM parameters
TEMPERATURE = 0.3
MAX_OUTPUT_TOKENS = 4096

# ─── Embedding Configuration ───────────────────────────────────────────────────
# FastEmbed model — ONNX-based, no torch/torchvision needed, runs pure Python
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# ─── RAG / Chunking Configuration ──────────────────────────────────────────────
CHUNK_SIZE = 400          # tokens per chunk
CHUNK_OVERLAP = 50        # overlap between chunks
TOP_K_RETRIEVAL = 5       # number of chunks to retrieve from FAISS

# ─── Supported File Types ──────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = [".pdf", ".docx"]

# ─── App Metadata ──────────────────────────────────────────────────────────────
APP_TITLE = "AI Resume Analyzer & Optimizer"
APP_ICON = "🧠"
APP_VERSION = "1.0.0"

# ─── API Configuration ─────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_RELOAD = os.getenv("API_RELOAD", "True").lower() in ("true", "1", "t")
