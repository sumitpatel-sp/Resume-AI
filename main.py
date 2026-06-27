"""
main.py  —  FastAPI Backend for AI Resume Analyzer & Optimizer
==============================================================

WHAT IS THIS FILE?
  This is the "brain" of our app — it runs as a web server.
  Streamlit (app.py) sends requests to this server, and this server
  does all the heavy lifting: reading resumes, running AI analysis, etc.

HOW DOES IT WORK?
  Think of this file like a restaurant kitchen:
    - app.py is the waiter taking orders from the user
    - main.py is the kitchen that actually cooks the food (runs AI)
    - The "food" here is JSON responses with resume analysis results

API ENDPOINTS (URLs that app.py calls):
  GET  /health    → Just checks if the server is running. Like a "ping".
  GET  /models    → Lists which AI providers we support.
  POST /extract   → Reads a PDF/DOCX file and returns the text.
  POST /analyze   → Analyzes resume vs job description → returns score + tips.
  POST /optimize  → Rewrites resume to be ATS-friendly → returns structured result.
  POST /chat      → Answers any question about the resume (like ChatGPT).

HOW TO RUN:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload

WHY FASTAPI?
  FastAPI is a modern Python framework for building APIs.
  It automatically generates documentation at http://localhost:8000/docs
  which is great for showing interviewers what each endpoint does.
"""

# ── Standard library ──────────────────────────────────────────────────────────
from typing import Any, Dict, List, Optional

# ── FastAPI ───────────────────────────────────────────────────────────────────
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Our own modules ───────────────────────────────────────────────────────────
from config import (
    GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY,
    DEFAULT_LLM_PROVIDER,
    GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL,
    TOP_K_RETRIEVAL, APP_VERSION,
    API_HOST, API_PORT, API_RELOAD,
)
from llm_factory import get_llm                         # builds the AI model object
from rag_pipeline import build_faiss_index, retrieve_context  # vector search
from utils.preprocessing import clean_text, truncate_text
from utils.kb_retriever import get_kb_guidance          # knowledge base retrieval
from chains.analysis_chain import build_analysis_chain
from chains.optimization_chain import build_optimization_chain
from chains.chatbot_chain import ask_resume_question


# ==============================================================================
# CREATE THE FASTAPI APP
# ==============================================================================

app = FastAPI(
    title="AI Resume Analyzer & Optimizer",
    description=(
        "This API analyzes resumes against job descriptions using AI. "
        "It supports Gemini, OpenAI, and HuggingFace language models."
    ),
    version=APP_VERSION,
    docs_url="/docs",     # visit http://localhost:8000/docs to see all endpoints
    redoc_url="/redoc",
)

# Allow requests from any origin (needed so Streamlit can talk to FastAPI)
# In a real production app, you would restrict this to specific domains.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def get_provider_and_key(provider: Optional[str], api_key: Optional[str]):
    """
    Figure out which AI provider to use and get the right API key.

    How it works:
      1. If provider is not given, use the default from .env (usually 'gemini')
      2. If api_key is not given, look it up from our .env file
      3. If we still have no API key, raise an error

    Example: provider='gemini', api_key=None → uses GOOGLE_API_KEY from .env
    """
    # Default to whatever is set in .env if not provided
    provider = (provider or DEFAULT_LLM_PROVIDER).lower().strip()

    # If user didn't send an API key, try to use the one from our .env file
    if not api_key:
        if provider == "gemini":
            api_key = GOOGLE_API_KEY
        elif provider == "openai":
            api_key = OPENAI_API_KEY
        elif provider == "huggingface":
            api_key = HUGGINGFACE_API_KEY

    # If we still have no key, the server cannot continue
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail=(
                f"No API key found for '{provider}'. "
                "Either pass it in the request body or add it to your .env file."
            ),
        )

    return provider, api_key


def extract_text_from_file(file: UploadFile) -> str:
    """
    Read a PDF or DOCX resume file and return its text content.

    How it works:
      - PDF files: we use PyPDFLoader to extract text page by page
      - DOCX files: we use python-docx to read each paragraph

    Why do we need this?
      AI models work with plain text, not binary file formats.
      So we convert the file → text before sending it to the AI.
    """
    import tempfile
    import os
    from pathlib import Path
    from langchain_community.document_loaders import PyPDFLoader

    # Check that the file is a supported type
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in (".pdf", ".docx"):
        raise HTTPException(
            status_code=400,
            detail=f"File type '{file_extension}' is not supported. Please upload a PDF or DOCX file.",
        )

    # Read the raw bytes from the uploaded file
    file_bytes = file.file.read()

    if file_extension == ".pdf":
        # Save to a temp file because PyPDFLoader needs a file path (not bytes)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        # Load all pages and join them into one big string
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        os.unlink(tmp_path)  # delete the temp file after reading
        text = "\n\n".join(page.page_content for page in pages)

    elif file_extension == ".docx":
        import io
        import docx
        # python-docx reads paragraphs, we join them all
        document = docx.Document(io.BytesIO(file_bytes))
        text = "\n\n".join(p.text for p in document.paragraphs if p.text.strip())

    # If the extracted text is empty, something went wrong
    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="Could not extract any text from the file. Is it a scanned image PDF?",
        )

    return text


def get_model_name(provider: str) -> str:
    """Return the model name string for a given provider. Used in responses."""
    if provider == "gemini":
        return GEMINI_MODEL
    elif provider == "openai":
        return OPENAI_MODEL
    else:
        return HUGGINGFACE_MODEL


# ==============================================================================
# REQUEST / RESPONSE SCHEMAS
# ==============================================================================
# These are like contracts: they define exactly what data we send and receive.
# Pydantic validates the data automatically — if something is wrong, FastAPI
# returns a helpful error message.

class ChatMessage(BaseModel):
    """One message in a conversation (either from user or AI assistant)."""
    role: str       # either "user" or "assistant"
    content: str    # the message text


class ChatRequest(BaseModel):
    """What the frontend sends when the user asks a question in the chat tab."""
    resume_text: str                        # full resume text (already extracted)
    job_description: Optional[str] = ""    # job description (optional for chat)
    message: str                            # the user's question
    history: Optional[List[ChatMessage]] = []  # previous messages in this conversation
    provider: Optional[str] = None         # "gemini", "openai", or "huggingface"
    api_key: Optional[str] = None          # API key (optional, falls back to .env)
    top_k: Optional[int] = TOP_K_RETRIEVAL # how many context chunks to retrieve


class AnalyzeResponse(BaseModel):
    """What the /analyze endpoint sends back to the frontend."""
    score: int                    # ATS match score 0-100
    matching_skills: List[str]    # skills in both resume AND job description
    missing_skills: List[str]     # skills in JD but NOT in resume
    strengths: List[str]          # what the candidate does well
    weaknesses: List[str]         # where the candidate falls short
    suggestions: List[str]        # actionable improvement tips
    # Knowledge Base fields (added by our KB retriever)
    target_role: str = ""              # detected role (e.g., "Machine Learning Engineer")
    retrieved_guidance: List[str] = [] # resume tips used in this analysis
    # Metadata
    provider_used: str            # which AI provider was used
    model_used: str               # which model was used


class OptimizeResponse(BaseModel):
    """What the /optimize endpoint sends back to the frontend."""
    rewritten_bullets: List[Dict[str, str]]  # list of {original, optimized} bullet pairs
    keyword_suggestions: List[str]           # keywords from JD to add to resume
    summary_suggestion: str                  # suggested new summary/objective text
    optimized_resume_text: str               # full rewritten resume as plain text
    # Knowledge Base fields
    target_role: str = ""
    retrieved_guidance: List[str] = []
    # Metadata
    provider_used: str
    model_used: str


class ChatResponse(BaseModel):
    """What the /chat endpoint sends back."""
    answer: str           # the AI's answer to the user's question
    provider_used: str
    model_used: str


# ==============================================================================
# ENDPOINT: GET /health
# ==============================================================================

@app.get("/health", tags=["System"])
def health_check():
    """
    Simple health check — returns 'ok' if the server is running.

    Streamlit uses this to show the green 'Connected' badge in the sidebar.
    """
    return {
        "status": "ok",
        "version": APP_VERSION,
        "default_provider": DEFAULT_LLM_PROVIDER,
    }


# ==============================================================================
# ENDPOINT: GET /models
# ==============================================================================

@app.get("/models", tags=["System"])
def list_models():
    """
    Lists all supported AI providers and their model names.

    Useful for showing interviewers the multi-provider support of this project.
    """
    return {
        "providers": {
            "gemini": {
                "model": GEMINI_MODEL,
                "env_key": "GOOGLE_API_KEY",
                "free_tier": True,
            },
            "openai": {
                "model": OPENAI_MODEL,
                "env_key": "OPENAI_API_KEY",
                "free_tier": False,
            },
            "huggingface": {
                "model": HUGGINGFACE_MODEL,
                "env_key": "HUGGINGFACE_API_KEY",
                "free_tier": True,
            },
        },
        "default": DEFAULT_LLM_PROVIDER,
    }


# ==============================================================================
# ENDPOINT: POST /extract
# ==============================================================================

@app.post("/extract", tags=["Resume"])
async def extract_resume_text(
    resume_file: UploadFile = File(..., description="The resume file (PDF or DOCX)"),
):
    """
    Read a resume file and return its plain text.

    This is used by the Chat tab: before chatting, we extract the resume text
    once and store it in Streamlit's session, so we don't re-upload every time.

    Input : PDF or DOCX file
    Output: { "text": "John Doe, Software Engineer..." }
    """
    try:
        text = extract_text_from_file(resume_file)
        return {"text": text.strip()}

    except HTTPException:
        raise  # pass through our own validation errors
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")


# ==============================================================================
# ENDPOINT: POST /analyze
# ==============================================================================

@app.post("/analyze", response_model=AnalyzeResponse, tags=["Resume"])
async def analyze_resume(
    resume_file: UploadFile = File(..., description="The resume file (PDF or DOCX)"),
    job_description: str    = Form(..., description="The full job description text"),
    provider: Optional[str] = Form(None, description="AI provider: gemini | openai | huggingface"),
    api_key: Optional[str]  = Form(None, description="API key (leave blank to use .env)"),
    top_k: int              = Form(TOP_K_RETRIEVAL, description="How many JD chunks to retrieve"),
):
    """
    Analyze a resume against a job description using AI.

    What this does step by step:
      1. Read the resume file → extract plain text
      2. Build a FAISS vector index from the job description
         (this lets us do semantic search — find the most relevant parts of the JD)
      3. Use our knowledge base to detect the target role and get resume tips
      4. Send resume + JD + tips to the AI model
      5. AI returns: score, matching skills, missing skills, strengths, weaknesses, suggestions
      6. We return all that to Streamlit as JSON

    Input : PDF/DOCX resume + job description text
    Output: JSON with score, skills, strengths, weaknesses, suggestions
    """
    try:
        # Step 1: Resolve which AI provider and key to use
        provider, api_key = get_provider_and_key(provider, api_key)
        llm = get_llm(provider, api_key)  # create the AI model object

        # Step 2: Extract text from the uploaded resume file
        resume_text = extract_text_from_file(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)  # keep it within token limits

        # Step 3: Build a FAISS index from the JD and retrieve the most relevant chunks
        # Why? The JD can be very long. We only pass the most relevant parts to the AI.
        faiss_index = build_faiss_index(job_description)
        jd_context  = retrieve_context(faiss_index, resume_text, k=top_k)

        # Step 4: Get knowledge base guidance
        # This detects the target role (e.g., "ML Engineer") and fetches relevant tips
        kb_info = get_kb_guidance(job_description)

        # Step 5: Run the analysis chain
        # This sends everything to the LLM and gets back structured JSON
        analysis_fn = build_analysis_chain(llm)
        result = analysis_fn({
            "jd_context":      jd_context,          # relevant JD chunks from FAISS
            "job_description": job_description[:3000],  # full JD (capped at 3000 chars)
            "resume_text":     resume_text,          # cleaned resume text
            "kb_guidance":     kb_info["kb_context_str"],  # resume tips from knowledge base
            "target_role":     kb_info["target_role"],     # detected role
        })

        # Step 6: Return the structured result to Streamlit
        return AnalyzeResponse(
            **result,                                       # unpack score, skills, etc.
            target_role        = kb_info["target_role"],
            retrieved_guidance = kb_info["retrieved_guidance"],
            provider_used      = provider,
            model_used         = get_model_name(provider),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


# ==============================================================================
# ENDPOINT: POST /optimize
# ==============================================================================

@app.post("/optimize", response_model=OptimizeResponse, tags=["Resume"])
async def optimize_resume(
    resume_file: UploadFile = File(..., description="The resume file (PDF or DOCX)"),
    job_description: str    = Form(..., description="The full job description text"),
    provider: Optional[str] = Form(None),
    api_key: Optional[str]  = Form(None),
    top_k: int              = Form(TOP_K_RETRIEVAL),
):
    """
    Optimize a resume to better match a job description.

    What this does:
      1. Same as /analyze: extract text, build FAISS index, get KB guidance
      2. Then sends everything to a different AI prompt (optimization_chain)
         which is designed to REWRITE bullets and improve resume content
      3. Returns:
           - rewritten_bullets:     original vs improved version of each bullet
           - keyword_suggestions:   missing keywords from the JD
           - summary_suggestion:    how to improve the summary section
           - optimized_resume_text: full rewritten resume as plain text

    Important: The AI is instructed NOT to invent fake skills or experience.
               It only improves wording, adds relevant keywords, and strengthens phrasing.
    """
    try:
        # Step 1: Resolve provider and key
        provider, api_key = get_provider_and_key(provider, api_key)
        llm = get_llm(provider, api_key)

        # Step 2: Extract and clean resume text
        resume_text = extract_text_from_file(resume_file)
        resume_text = clean_text(resume_text)
        resume_text = truncate_text(resume_text, max_words=1500)

        # Step 3: Build FAISS index and retrieve relevant JD context
        faiss_index = build_faiss_index(job_description)
        jd_context  = retrieve_context(faiss_index, resume_text, k=top_k)

        # Step 4: Get knowledge base guidance (same as analyze)
        kb_info = get_kb_guidance(job_description)

        # Step 5: Run the optimization chain
        # This uses a different prompt than analysis — it asks the AI to rewrite
        optimize_fn = build_optimization_chain(llm)
        result = optimize_fn({
            "job_description": job_description[:3000],
            "jd_context":      jd_context,
            "resume_text":     resume_text,
            "kb_guidance":     kb_info["kb_context_str"],
            "target_role":     kb_info["target_role"],
        })

        # Step 6: Return structured optimization result
        return OptimizeResponse(
            rewritten_bullets     = result.get("rewritten_bullets", []),
            keyword_suggestions   = result.get("keyword_suggestions", []),
            summary_suggestion    = result.get("summary_suggestion", ""),
            optimized_resume_text = result.get("optimized_resume_text", ""),
            target_role           = kb_info["target_role"],
            retrieved_guidance    = kb_info["retrieved_guidance"],
            provider_used         = provider,
            model_used            = get_model_name(provider),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


# ==============================================================================
# ENDPOINT: POST /chat
# ==============================================================================

@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_with_resume(request: ChatRequest):
    """
    Chat with the AI about your resume — like ChatGPT but resume-aware.

    How conversation history works:
      This API is STATELESS — it doesn't remember past conversations on its own.
      Instead, Streamlit sends the full conversation history with every request.
      We use the last 6 messages as context so the AI understands the conversation.

    Example request body:
      {
        "resume_text": "John Doe, Software Engineer...",
        "job_description": "We are looking for...",
        "message": "What skills am I missing?",
        "history": [
          {"role": "user",      "content": "What are my strengths?"},
          {"role": "assistant", "content": "Your strengths are..."}
        ],
        "provider": "gemini"
      }
    """
    try:
        # Resolve provider and key
        provider, api_key = get_provider_and_key(request.provider, request.api_key)
        llm = get_llm(provider, api_key)

        # Format the last 6 messages as a readable conversation string
        # (we limit to 6 to avoid sending too many tokens to the AI)
        recent_messages = (request.history or [])[-6:]
        history_text = "\n".join(
            f"{'User' if m.role == 'user' else 'AI'}: {m.content}"
            for m in recent_messages
        )

        # Send the question to the chatbot chain
        # It uses the resume text + RAG (FAISS) + conversation history to answer
        answer = ask_resume_question(
            llm=llm,
            resume_text=request.resume_text,
            rag_pipeline=(build_faiss_index, retrieve_context),
            user_query=request.message,
            history=history_text,
        )

        return ChatResponse(
            answer        = answer,
            provider_used = provider,
            model_used    = get_model_name(provider),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


# ==============================================================================
# RUN THE SERVER (only when running this file directly)
# ==============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=API_RELOAD)
