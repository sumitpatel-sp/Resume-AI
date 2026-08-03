"""
app.py — AI Resume Analyzer & Career Suite (Streamlit Frontend)
================================================================

Tabs:
  1. 🔍 Analyze    — Resume vs JD analysis (ATS score + gap analysis)
  2. ✍️ Rewrite    — AI Resume Rewriter (improved bullets, grammar)
  3. 🎯 Match      — Deep Resume vs JD matching (semantic + keyword score)
  4. 🔧 Tailor     — Resume Tailoring Engine (JD-specific optimization)
  5. ✉️ Cover Letter — AI Cover Letter Generator (5 styles)
  6. 🎤 Interview  — Interview Question Generator (25 questions, 5 categories)
  7. 📝 Evaluate   — Interview Answer Evaluator (7 dimensions + feedback)
  8. 💬 Chat       — Chat with your resume (AI assistant)

HOW TO RUN:
  1. uvicorn main:app --reload --port 8000
  2. streamlit run app.py
"""

import io
import requests
from typing import Dict, Any, List, Optional

import streamlit as st

from config import (
    APP_TITLE, APP_ICON, APP_VERSION,
    GOOGLE_API_KEY, OPENAI_API_KEY, HUGGINGFACE_API_KEY,
    DEFAULT_LLM_PROVIDER,
    GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL,
    TOP_K_RETRIEVAL,
    API_HOST, API_PORT,
)

# ── FastAPI base URL ──────────────────────────────────────────────────────────
API_BASE_URL = f"http://{API_HOST if API_HOST != '0.0.0.0' else '127.0.0.1'}:{API_PORT}"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Career Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --primary:        #7C6FFF;
    --primary-light:  #A89BFF;
    --primary-dark:   #5347CC;
    --primary-glow:   rgba(124,111,255,0.25);
    --accent:         #06D6A0;
    --accent-glow:    rgba(6,214,160,0.2);
    --amber:          #FFB347;
    --rose:           #FF6B8A;
    --blue:           #60B4FF;
    --bg-base:        #080812;
    --bg-surface:     #0F0F20;
    --bg-card:        #141428;
    --bg-card-hover:  #1A1A35;
    --border:         rgba(124,111,255,0.18);
    --border-bright:  rgba(124,111,255,0.45);
    --border-subtle:  rgba(255,255,255,0.06);
    --text-primary:   #EEEEFF;
    --text-secondary: #9090B8;
    --text-muted:     #555580;
    --shadow-sm:      0 2px 8px rgba(0,0,0,0.4);
    --shadow-md:      0 4px 24px rgba(0,0,0,0.5);
    --shadow-primary: 0 4px 24px rgba(124,111,255,0.3);
    --radius-sm:      8px;
    --radius-md:      14px;
    --radius-lg:      20px;
    --radius-xl:      28px;
    --transition:     all 0.22s cubic-bezier(0.4,0,0.2,1);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif !important;
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
    -webkit-font-smoothing: antialiased;
}
#MainMenu, footer, header { visibility: hidden; }
.main .block-container { padding: 1.5rem 2rem !important; max-width: 1320px !important; }

body::before {
    content: '';
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        radial-gradient(ellipse 80% 50% at 20% 0%, rgba(124,111,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 100%, rgba(6,214,160,0.05) 0%, transparent 60%);
    pointer-events: none; z-index: 0;
}

/* HERO */
.hero-header {
    background: linear-gradient(135deg, #0F0F20 0%, #131325 50%, #0D1A30 100%);
    border: 1px solid var(--border); border-radius: var(--radius-xl);
    padding: 2.5rem 3rem; margin-bottom: 2rem;
    position: relative; overflow: hidden;
    box-shadow: var(--shadow-md), inset 0 1px 0 rgba(255,255,255,0.05);
}
.hero-header::before {
    content: ''; position: absolute; top: -60%; right: -8%;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(124,111,255,0.12) 0%, transparent 65%);
    border-radius: 50%; pointer-events: none;
}
.hero-title {
    font-family: 'Outfit', sans-serif; font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(135deg, #A89BFF 0%, #7C6FFF 40%, #06D6A0 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin: 0 0 0.5rem 0; line-height: 1.15; letter-spacing: -0.02em;
}
.hero-subtitle { color: var(--text-secondary); font-size: 1rem; margin: 0; line-height: 1.7; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: rgba(124,111,255,0.12); border: 1px solid rgba(124,111,255,0.35);
    color: var(--primary-light); padding: 0.3rem 0.9rem; border-radius: 30px;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; margin-bottom: 1rem;
    text-transform: uppercase;
}
.hero-badge::before { content: '●'; font-size: 0.5rem; color: var(--accent); animation: pulse-dot 2s infinite; }
@keyframes pulse-dot { 0%,100% { opacity:1; } 50% { opacity:0.3; } }

/* FEATURE BADGES in hero */
.feature-pills { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 1rem; }
.feature-pill {
    background: rgba(6,214,160,0.08); border: 1px solid rgba(6,214,160,0.2);
    color: var(--accent); padding: 0.25rem 0.7rem; border-radius: 30px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.04em;
}

/* API STATUS */
.api-status-ok  { background: rgba(6,214,160,0.08); border: 1px solid rgba(6,214,160,0.3); color: var(--accent); padding: 0.4rem 1rem; border-radius: var(--radius-sm); font-size: 0.8rem; font-weight: 600; display: inline-flex; align-items: center; gap: 0.4rem; }
.api-status-err { background: rgba(255,107,138,0.08); border: 1px solid rgba(255,107,138,0.3); color: var(--rose); padding: 0.4rem 1rem; border-radius: var(--radius-sm); font-size: 0.8rem; font-weight: 600; }

/* SCORE CARD */
.score-card {
    background: linear-gradient(145deg, var(--bg-card), var(--bg-surface));
    border: 1px solid var(--border); border-radius: var(--radius-lg);
    padding: 2rem; text-align: center; margin-bottom: 1.5rem;
    box-shadow: var(--shadow-sm); transition: var(--transition);
}
.score-card:hover { border-color: var(--border-bright); box-shadow: var(--shadow-primary); }
.score-circle {
    width: 140px; height: 140px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 2.8rem; font-weight: 800; font-family: 'Outfit', sans-serif;
    margin: 0.5rem auto; position: relative;
}
.score-circle::after { content: ''; position: absolute; inset: -4px; border-radius: 50%; background: inherit; filter: blur(12px); opacity: 0.35; z-index: -1; }
.score-high { background: conic-gradient(var(--accent) 0%, rgba(6,214,160,0.1) 100%); color: var(--accent); box-shadow: 0 0 48px rgba(6,214,160,0.25); }
.score-mid  { background: conic-gradient(var(--amber) 0%, rgba(255,179,71,0.1) 100%); color: var(--amber); box-shadow: 0 0 48px rgba(255,179,71,0.25); }
.score-low  { background: conic-gradient(var(--rose) 0%, rgba(255,107,138,0.1) 100%); color: var(--rose); box-shadow: 0 0 48px rgba(255,107,138,0.25); }

/* INFO CARD */
.info-card { background: var(--bg-card); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); padding: 1.3rem 1.6rem; margin-bottom: 1rem; transition: var(--transition); box-shadow: var(--shadow-sm); }
.info-card:hover { border-color: var(--border-bright); transform: translateY(-3px); box-shadow: var(--shadow-primary); }
.card-title { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 0.85rem; }
.card-title.success { color: var(--accent); }
.card-title.danger  { color: var(--rose); }
.card-title.primary { color: var(--primary-light); }
.card-title.amber   { color: var(--amber); }
.card-title.blue    { color: var(--blue); }

/* TAGS */
.tag-container { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.tag { display: inline-block; padding: 0.32rem 0.75rem; border-radius: 30px; font-size: 0.76rem; font-weight: 600; border: 1px solid transparent; letter-spacing: 0.02em; transition: var(--transition); }
.tag:hover { transform: translateY(-1px); }
.tag-green  { background: rgba(6,214,160,0.1);   border-color: rgba(6,214,160,0.3);   color: var(--accent); }
.tag-red    { background: rgba(255,107,138,0.1); border-color: rgba(255,107,138,0.3); color: var(--rose); }
.tag-purple { background: rgba(124,111,255,0.12); border-color: rgba(124,111,255,0.35); color: var(--primary-light); }
.tag-amber  { background: rgba(255,179,71,0.1);  border-color: rgba(255,179,71,0.3);  color: var(--amber); }
.tag-blue   { background: rgba(96,180,255,0.1);  border-color: rgba(96,180,255,0.3);  color: var(--blue); }

/* LIST ITEMS */
.suggestion-item { background: rgba(124,111,255,0.05); border-left: 3px solid var(--primary); padding: 0.65rem 1rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; margin-bottom: 0.5rem; font-size: 0.89rem; line-height: 1.6; transition: var(--transition); }
.suggestion-item:hover { background: rgba(124,111,255,0.1); padding-left: 1.3rem; }
.strength-item { background: rgba(6,214,160,0.05); border-left: 3px solid var(--accent); padding: 0.65rem 1rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; margin-bottom: 0.5rem; font-size: 0.89rem; line-height: 1.6; transition: var(--transition); }
.strength-item:hover { background: rgba(6,214,160,0.1); padding-left: 1.3rem; }
.weakness-item { background: rgba(255,107,138,0.05); border-left: 3px solid var(--rose); padding: 0.65rem 1rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; margin-bottom: 0.5rem; font-size: 0.89rem; line-height: 1.6; transition: var(--transition); }
.weakness-item:hover { background: rgba(255,107,138,0.1); padding-left: 1.3rem; }

/* QUESTION CARD */
.question-card {
    background: var(--bg-card); border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md); padding: 1.2rem 1.5rem; margin-bottom: 0.8rem;
    transition: var(--transition); position: relative;
}
.question-card:hover { border-color: var(--border-bright); box-shadow: var(--shadow-primary); }
.question-num { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.4rem; }
.question-text { font-size: 0.92rem; font-weight: 600; color: var(--text-primary); line-height: 1.5; }
.question-why { font-size: 0.8rem; color: var(--text-muted); margin-top: 0.4rem; font-style: italic; }

/* SCORE RING (small) */
.score-ring { display: inline-flex; align-items: center; justify-content: center; width: 54px; height: 54px; border-radius: 50%; font-size: 1.1rem; font-weight: 800; font-family: 'Outfit', sans-serif; border: 3px solid; }
.ring-green { border-color: var(--accent); color: var(--accent); background: rgba(6,214,160,0.08); }
.ring-amber { border-color: var(--amber); color: var(--amber); background: rgba(255,179,71,0.08); }
.ring-red   { border-color: var(--rose);  color: var(--rose);  background: rgba(255,107,138,0.08); }

/* SIDEBAR */
section[data-testid="stSidebar"] { background: var(--bg-card) !important; border-right: 1px solid var(--border) !important; }

/* TABS */
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; background: transparent; border-bottom: 1px solid var(--border-subtle); }
.stTabs [data-baseweb="tab"] { background: transparent; border-radius: var(--radius-sm) var(--radius-sm) 0 0; padding: 0.65rem 1.4rem; font-size: 0.85rem; font-weight: 500; color: var(--text-secondary); border: 1px solid transparent; border-bottom: none; transition: var(--transition); }
.stTabs [data-baseweb="tab"]:hover { color: var(--primary-light); background: rgba(124,111,255,0.06); }
.stTabs [aria-selected="true"] { background: var(--bg-card) !important; color: var(--primary-light) !important; border-color: var(--border) !important; box-shadow: 0 -2px 0 var(--primary) inset; }

/* BUTTONS */
.stButton > button { background: linear-gradient(135deg, var(--primary), var(--primary-dark)) !important; color: white !important; border: none !important; border-radius: var(--radius-sm) !important; padding: 0.65rem 1.6rem !important; font-weight: 600 !important; font-size: 0.9rem !important; width: 100%; transition: var(--transition) !important; box-shadow: 0 2px 12px rgba(124,111,255,0.25) !important; }
.stButton > button:hover { background: linear-gradient(135deg, var(--primary-light), var(--primary)) !important; transform: translateY(-2px) !important; box-shadow: var(--shadow-primary) !important; }
.stButton > button:active { transform: translateY(0) !important; }

/* FORMS */
.stFileUploader { background: var(--bg-card) !important; border: 2px dashed var(--border) !important; border-radius: var(--radius-md) !important; padding: 1rem !important; transition: var(--transition) !important; }
.stFileUploader:hover { border-color: var(--border-bright) !important; }
.stTextArea textarea { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: var(--radius-md) !important; color: var(--text-primary) !important; font-size: 0.88rem !important; line-height: 1.65 !important; resize: vertical !important; transition: var(--transition) !important; }
.stTextArea textarea:focus { border-color: var(--border-bright) !important; box-shadow: 0 0 0 3px var(--primary-glow) !important; }
.stSelectbox > div > div { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: var(--radius-md) !important; color: var(--text-primary) !important; }
hr { border-color: var(--border-subtle) !important; }
.stAlert { border-radius: var(--radius-md) !important; }

/* CHAT */
.chat-welcome { background: linear-gradient(145deg, var(--bg-card) 0%, var(--bg-surface) 100%); border: 1px solid var(--border); border-radius: var(--radius-xl); padding: 2.5rem; text-align: center; margin: 1.5rem 0; box-shadow: var(--shadow-md); }
.chat-suggestion-btn > div > button { background: rgba(124,111,255,0.07) !important; border: 1px solid rgba(124,111,255,0.22) !important; color: var(--primary-light) !important; font-size: 0.8rem !important; font-weight: 500 !important; padding: 0.4rem 0.9rem !important; border-radius: 30px !important; width: auto !important; min-width: unset !important; transition: var(--transition) !important; box-shadow: none !important; }
.chat-suggestion-btn > div > button:hover { background: rgba(124,111,255,0.18) !important; border-color: var(--primary) !important; color: white !important; transform: translateY(-1px) !important; }
.stChatInput > div { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: var(--radius-md) !important; }
.stChatInput > div:focus-within { border-color: var(--border-bright) !important; box-shadow: 0 0 0 3px var(--primary-glow) !important; }
[data-testid="stChatMessage"] { background: transparent !important; border: none !important; padding: 0.4rem 0 !important; }

/* COVER LETTER */
.cover-letter-box { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 2rem; font-size: 0.92rem; line-height: 1.8; color: var(--text-primary); white-space: pre-wrap; font-family: 'Georgia', serif; }

/* DIFF CARD */
.diff-original { background: rgba(255,107,138,0.06); border-left: 3px solid var(--rose); padding: 0.7rem 1rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; font-size: 0.87rem; margin-bottom: 0.3rem; }
.diff-improved { background: rgba(6,214,160,0.06); border-left: 3px solid var(--accent); padding: 0.7rem 1rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; font-size: 0.87rem; }
.diff-reason   { background: rgba(124,111,255,0.05); border-left: 3px solid var(--primary); padding: 0.5rem 1rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; font-size: 0.8rem; color: var(--text-secondary); font-style: italic; margin-top: 0.3rem; }

/* EVAL SCORE BAR */
.eval-row { display: flex; align-items: center; gap: 1rem; margin-bottom: 0.7rem; }
.eval-label { font-size: 0.82rem; font-weight: 600; color: var(--text-secondary); min-width: 160px; }
.eval-bar-bg { flex: 1; background: rgba(255,255,255,0.05); border-radius: 6px; height: 8px; overflow: hidden; }
.eval-bar { height: 100%; border-radius: 6px; }
.eval-score { font-size: 0.9rem; font-weight: 700; min-width: 30px; text-align: right; }

/* SECTION LABEL */
.section-label { font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em; color: var(--text-muted); display: flex; align-items: center; gap: 0.6rem; margin: 1.5rem 0 1rem; }
.section-label::after { content: ''; flex: 1; height: 1px; background: var(--border-subtle); }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# API CLIENT FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def check_api_health() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _post_multipart(endpoint: str, form_data: dict, file_bytes: bytes, filename: str, timeout: int = 300) -> dict:
    """Helper: POST multipart form with a resume file."""
    response = requests.post(
        f"{API_BASE_URL}{endpoint}",
        data=form_data,
        files={"resume_file": (filename, file_bytes, "application/octet-stream")},
        timeout=timeout,
    )
    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    return response.json()


def api_analyze(file_bytes, filename, jd, provider, api_key, top_k):
    return _post_multipart("/analyze", {"job_description": jd, "provider": provider, "api_key": api_key, "top_k": top_k}, file_bytes, filename)


def api_rewrite(file_bytes, filename, provider, api_key):
    return _post_multipart("/resume/rewrite", {"provider": provider, "api_key": api_key}, file_bytes, filename, timeout=300)


def api_match(file_bytes, filename, jd, provider, api_key):
    return _post_multipart("/resume/match", {"job_description": jd, "provider": provider, "api_key": api_key}, file_bytes, filename)


def api_tailor(file_bytes, filename, jd, provider, api_key):
    return _post_multipart("/resume/tailor", {"job_description": jd, "provider": provider, "api_key": api_key}, file_bytes, filename)


def api_cover_letter(file_bytes, filename, jd, company, role, style, hiring_manager, provider, api_key):
    return _post_multipart(
        "/cover-letter/generate",
        {"job_description": jd, "company_name": company, "role": role, "style": style,
         "hiring_manager": hiring_manager, "provider": provider, "api_key": api_key},
        file_bytes, filename,
    )


def api_interview_questions(file_bytes, filename, jd, role, difficulty, provider, api_key):
    return _post_multipart(
        "/interview/questions",
        {"job_description": jd, "role": role, "difficulty": difficulty, "provider": provider, "api_key": api_key},
        file_bytes, filename,
    )


def api_evaluate(question, answer, resume_text, jd, provider, api_key):
    response = requests.post(
        f"{API_BASE_URL}/interview/evaluate",
        json={"question": question, "candidate_answer": answer, "resume_text": resume_text,
              "job_description": jd, "provider": provider, "api_key": api_key},
        timeout=180,
    )
    if response.status_code != 200:
        raise RuntimeError(f"API error {response.status_code}: {response.json().get('detail', response.text)}")
    return response.json()


def api_optimize(file_bytes, filename, jd, provider, api_key, top_k):
    return _post_multipart("/optimize", {"job_description": jd, "provider": provider, "api_key": api_key, "top_k": top_k}, file_bytes, filename)


def api_chat(resume_text, message, history, provider, api_key, top_k):
    response = requests.post(
        f"{API_BASE_URL}/chat",
        json={"resume_text": resume_text, "message": message, "history": history,
              "provider": provider, "api_key": api_key, "top_k": top_k},
        timeout=180,
    )
    if response.status_code != 200:
        raise RuntimeError(f"API error {response.status_code}: {response.json().get('detail', response.text)}")
    return response.json()


def api_extract(file_bytes, filename):
    response = requests.post(
        f"{API_BASE_URL}/extract",
        files={"resume_file": (filename, file_bytes, "application/octet-stream")},
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(response.json().get("detail", response.text))
    return response.json().get("text", "")


# ══════════════════════════════════════════════════════════════════════════════
# UI HELPER COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

def render_score_card(score: int, label_prefix: str = "ATS MATCH"):
    if score >= 70:   css, label = "score-high", "Great Match! 🎉"
    elif score >= 45: css, label = "score-mid",  "Moderate Match ⚡"
    else:             css, label = "score-low",  "Needs Work 🔧"
    color = '#06D6A0' if score >= 70 else '#FFB347' if score >= 45 else '#FF6B8A'
    st.markdown(f"""
    <div class="score-card">
        <div style="color:var(--text-secondary);font-size:0.82rem;text-transform:uppercase;letter-spacing:0.1em;">{label_prefix} SCORE</div>
        <div class="score-circle {css}">{score}</div>
        <div style="font-size:0.72rem;margin-top:0.4rem;color:var(--text-secondary);">out of 100</div>
        <div style="margin-top:0.6rem;font-size:0.95rem;font-weight:600;color:{color}">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_progress_bar(score: int, color: str = "#7C6FFF"):
    st.markdown(f"""
    <div style="background:rgba(255,255,255,0.05);border-radius:10px;height:10px;overflow:hidden;margin:0.4rem 0;">
        <div style="width:{score}%;height:100%;background:linear-gradient(90deg,{color},{color}88);border-radius:10px;"></div>
    </div>""", unsafe_allow_html=True)


def render_tags(items: list, tag_type: str = "green"):
    if not items:
        st.markdown("<span style='color:#A0A0C0;font-size:0.85rem;'>None identified</span>", unsafe_allow_html=True)
        return
    tags = "".join(f'<span class="tag tag-{tag_type}">{s}</span>' for s in items)
    st.markdown(f'<div class="tag-container">{tags}</div>', unsafe_allow_html=True)


def render_list(items: list, item_class: str = "suggestion-item"):
    if not items:
        st.markdown("<span style='color:#A0A0C0;font-size:0.85rem;'>None identified</span>", unsafe_allow_html=True)
        return
    st.markdown("".join(f'<div class="{item_class}">• {item}</div>' for item in items), unsafe_allow_html=True)


def render_eval_bar(label: str, score: int):
    """Render a labeled score bar for interview evaluation."""
    color = "#06D6A0" if score >= 8 else "#FFB347" if score >= 5 else "#FF6B8A"
    pct = score * 10
    st.markdown(f"""
    <div class="eval-row">
        <div class="eval-label">{label}</div>
        <div class="eval-bar-bg">
            <div class="eval-bar" style="width:{pct}%;background:{color};"></div>
        </div>
        <div class="eval-score" style="color:{color};">{score}/10</div>
    </div>""", unsafe_allow_html=True)


def provider_info_block(provider_labels: dict, provider: str, model: str, api_key: str):
    key_color = "#06D6A0" if api_key else "#FF6B8A"
    key_label = "✅ Key loaded" if api_key else "❌ Key missing"
    st.markdown(f"""
    <div style='background:rgba(108,99,255,0.08);border:1px solid rgba(108,99,255,0.25);
                border-radius:10px;padding:0.75rem 1rem;font-size:0.82rem;margin-top:0.5rem;'>
        <div style='color:#8B85FF;font-weight:600;'>{provider_labels[provider]}</div>
        <div style='color:#A0A0C0;margin-top:0.2rem;font-size:0.75rem;'>{model}</div>
        <div style='color:{key_color};margin-top:0.3rem;font-size:0.75rem;'>{key_label}</div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center;padding:1rem 0;'>
            <div style='font-size:2.5rem;'>🧠</div>
            <div style='font-family:Outfit;font-weight:800;font-size:1.15rem;
                        background:linear-gradient(135deg,#A89BFF,#06D6A0);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
                AI Career Suite
            </div>
            <div style='color:#A0A0C0;font-size:0.7rem;margin-top:0.2rem;'>
                v1.1.0 · 8 AI Features
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # API Status
        st.markdown("**🔌 API Server**")
        api_ok = check_api_health()
        if api_ok:
            st.markdown(f"<div class='api-status-ok'>✅ Connected — {API_BASE_URL}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='api-status-err'>❌ Offline — {API_BASE_URL}</div>", unsafe_allow_html=True)
            st.warning("Start the API server:\n```\nuvicorn main:app --reload --port 8000\n```")

        st.divider()

        # LLM Provider
        st.markdown("**🤖 LLM Provider**")
        provider_options = ["gemini", "openai", "huggingface"]
        provider_labels  = {
            "gemini":      "🌟 Google Gemini (Free)",
            "openai":      "🟢 OpenAI GPT",
            "huggingface": "🤗 HuggingFace (Free)",
        }
        provider = st.selectbox(
            "Select provider", options=provider_options,
            index=provider_options.index(DEFAULT_LLM_PROVIDER) if DEFAULT_LLM_PROVIDER in provider_options else 0,
            format_func=lambda x: provider_labels[x], label_visibility="collapsed",
        )
        model_map = {"gemini": GEMINI_MODEL, "openai": OPENAI_MODEL, "huggingface": HUGGINGFACE_MODEL}
        key_map   = {"gemini": GOOGLE_API_KEY, "openai": OPENAI_API_KEY, "huggingface": HUGGINGFACE_API_KEY}
        model   = model_map[provider]
        api_key = key_map[provider]
        provider_info_block(provider_labels, provider, model, api_key)

        st.divider()

        st.markdown("**⚙️ RAG Settings**")
        top_k = st.slider("Context chunks (top-k)", 1, 10, TOP_K_RETRIEVAL)

        st.divider()

        with st.expander("📖 How to use"):
            st.markdown("""
            **Step 1**: Start FastAPI server
            ```
            uvicorn main:app --reload
            ```
            **Step 2**: Upload your resume (PDF/DOCX) in the input section

            **Step 3**: Paste the job description

            **Step 4**: Use any of the 8 AI features:
            - 🔍 **Analyze** — ATS score & gap analysis
            - ✍️ **Rewrite** — AI resume rewriter
            - 🎯 **Match** — Deep JD matching
            - 🔧 **Tailor** — JD-specific tailoring
            - ✉️ **Cover Letter** — AI generated
            - 🎤 **Interview** — 25 questions
            - 📝 **Evaluate** — Answer evaluation
            - 💬 **Chat** — AI assistant
            """)

        st.divider()
        st.markdown(
            "<div style='color:#A0A0C0;font-size:0.7rem;text-align:center;'>AI Career Suite · FastAPI + Streamlit</div>",
            unsafe_allow_html=True,
        )

    return {"provider": provider, "api_key": api_key, "top_k": top_k, "api_ok": api_ok}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    config   = render_sidebar()
    provider = config["provider"]
    api_key  = config["api_key"]
    top_k    = config["top_k"]
    api_ok   = config["api_ok"]

    # ── Hero Header ────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">&#128640; FastAPI · LangChain · FAISS · RAG-Powered</div>
        <div class="hero-title">AI Resume & Career Suite</div>
        <div class="hero-subtitle">
            Analyze, rewrite, tailor, and match your resume with AI. Generate cover letters,
            prepare for interviews, and get evaluated — all in one powerful tool.
        </div>
        <div class="feature-pills">
            <span class="feature-pill">✦ ATS Analysis</span>
            <span class="feature-pill">✦ AI Rewriter</span>
            <span class="feature-pill">✦ JD Matching</span>
            <span class="feature-pill">✦ Resume Tailor</span>
            <span class="feature-pill">✦ Cover Letter</span>
            <span class="feature-pill">✦ Interview Prep</span>
            <span class="feature-pill">✦ Answer Evaluator</span>
            <span class="feature-pill">✦ AI Chat</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Guard: API must be running ─────────────────────────────────────────────
    if not api_ok:
        st.error("❌ FastAPI server is not running.\n```\nuvicorn main:app --reload --port 8000\n```")
        st.stop()

    if not api_key:
        key_env = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY", "huggingface": "HUGGINGFACE_API_KEY"}.get(provider, "API_KEY")
        st.error(f"❌ No API key for **{provider}**. Add `{key_env}=your_key` to `.env` and restart.")
        st.stop()

    # ── Shared Input Section ───────────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1], gap="large")
    with col_left:
        st.markdown("### 📄 Upload Resume")
        uploaded = st.file_uploader("Upload", type=["pdf", "docx"], label_visibility="collapsed")
        if uploaded:
            st.success(f"✅ **{uploaded.name}** ({uploaded.size / 1024:.1f} KB)")
            file_bytes = uploaded.read()
            st.session_state["resume_file_bytes"] = file_bytes
            st.session_state["resume_filename"]   = uploaded.name
            # Auto-extract text for chat tab
            st.session_state.pop("resume_text_for_chat", None)

    with col_right:
        st.markdown("### 💼 Job Description")
        jd_text = st.text_area("JD", height=180, placeholder="Paste the full job description here...", label_visibility="collapsed")
        if jd_text:
            st.caption(f"📊 {len(jd_text.split())} words · {len(jd_text)} chars")

    st.divider()

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "🔍  Analyze",
        "✍️  Rewrite",
        "🎯  Match",
        "🔧  Tailor",
        "✉️  Cover Letter",
        "🎤  Interview",
        "📝  Evaluate",
        "💬  Chat",
    ])
    tab_analyze, tab_rewrite, tab_match, tab_tailor, tab_cover, tab_interview, tab_evaluate, tab_chat = tabs

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — ANALYZE
    # ══════════════════════════════════════════════════════════════════════════
    with tab_analyze:
        st.markdown("### 🔍 Resume vs Job Description Analysis")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Get your ATS match score, skill gap analysis, strengths, weaknesses, and actionable improvement tips.</p>", unsafe_allow_html=True)

        if st.button("🚀 Analyze Resume", use_container_width=True, key="btn_analyze"):
            errors = []
            if "resume_file_bytes" not in st.session_state: errors.append("Upload your resume (PDF or DOCX)")
            if not jd_text.strip():                          errors.append("Paste the job description")
            for e in errors: st.error(f"❌ {e}")
            if not errors:
                try:
                    with st.spinner("🤖 Analyzing resume against job description…"):
                        result = api_analyze(
                            st.session_state["resume_file_bytes"],
                            st.session_state["resume_filename"],
                            jd_text, provider, api_key, top_k,
                        )
                    st.session_state["analysis_result"] = result
                    st.success("✅ Analysis complete!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "analysis_result" in st.session_state:
            r = st.session_state["analysis_result"]
            if r.get("provider_used"):
                st.caption(f"🤖 Analyzed by **{r['provider_used']}** · `{r.get('model_used','')}`")

            col_s, col_stats = st.columns([1, 2])
            with col_s:
                render_score_card(r.get("score", 0))
            with col_stats:
                c1, c2, c3 = st.columns(3)
                c1.metric("✅ Matching", len(r.get("matching_skills", [])))
                c2.metric("❌ Missing",  len(r.get("missing_skills", [])))
                c3.metric("💡 Tips",     len(r.get("suggestions", [])))
                score = r.get("score", 0)
                color = "#06D6A0" if score >= 70 else "#FFB347" if score >= 45 else "#FF6B8A"
                st.markdown("**Score Breakdown**")
                render_progress_bar(score, color)

            st.divider()
            col_m, col_mi = st.columns(2)
            with col_m:
                st.markdown('<div class="info-card"><div class="card-title success">✅ Matching Skills</div>', unsafe_allow_html=True)
                render_tags(r.get("matching_skills", []), "green")
                st.markdown('</div>', unsafe_allow_html=True)
            with col_mi:
                st.markdown('<div class="info-card"><div class="card-title danger">❌ Missing Skills</div>', unsafe_allow_html=True)
                render_tags(r.get("missing_skills", []), "red")
                st.markdown('</div>', unsafe_allow_html=True)

            col_st, col_wk = st.columns(2)
            with col_st:
                st.markdown('<div class="info-card"><div class="card-title success">💪 Strengths</div>', unsafe_allow_html=True)
                render_list(r.get("strengths", []), "strength-item")
                st.markdown('</div>', unsafe_allow_html=True)
            with col_wk:
                st.markdown('<div class="info-card"><div class="card-title danger">⚠️ Weaknesses</div>', unsafe_allow_html=True)
                render_list(r.get("weaknesses", []), "weakness-item")
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="info-card"><div class="card-title primary">💡 Improvement Suggestions</div>', unsafe_allow_html=True)
            render_list(r.get("suggestions", []), "suggestion-item")
            st.markdown('</div>', unsafe_allow_html=True)

            with st.expander("🔍 Raw JSON"):
                st.json(r)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — AI RESUME REWRITER
    # ══════════════════════════════════════════════════════════════════════════
    with tab_rewrite:
        st.markdown("### ✍️ AI Resume Rewriter")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Rewrites every bullet point into ATS-friendly, achievement-oriented format. Improves grammar, replaces passive voice, suggests stronger action verbs. <strong>Never invents fake experience.</strong></p>", unsafe_allow_html=True)

        if st.button("✍️ Rewrite My Resume", use_container_width=True, key="btn_rewrite"):
            if "resume_file_bytes" not in st.session_state:
                st.error("❌ Upload your resume first")
            else:
                try:
                    with st.spinner("✍️ AI is rewriting your resume…"):
                        result = api_rewrite(
                            st.session_state["resume_file_bytes"],
                            st.session_state["resume_filename"],
                            provider, api_key,
                        )
                    st.session_state["rewrite_result"] = result
                    st.success("✅ Rewrite complete!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "rewrite_result" in st.session_state:
            r = st.session_state["rewrite_result"]
            changes = r.get("changes", [])

            st.markdown(f"#### 📊 {len(changes)} improvements made")
            st.divider()

            # Changes list
            st.markdown("#### 🔄 Before & After Comparison")
            for i, c in enumerate(changes, 1):
                with st.expander(f"Change {i}: {c.get('original','')[:70]}…", expanded=(i <= 3)):
                    st.markdown(f'<div class="diff-original">🔴 <strong>Original:</strong> {c.get("original","")}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="diff-improved">🟢 <strong>Improved:</strong> {c.get("improved","")}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="diff-reason">💡 <strong>Why:</strong> {c.get("reason","")}</div>', unsafe_allow_html=True)

            st.divider()
            st.markdown("#### 📄 Full Optimized Resume")
            full_text = r.get("optimized_resume", "")
            st.code(full_text, language=None)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button("⬇️ Download as .txt", full_text.encode("utf-8"), "rewritten_resume.txt", "text/plain", use_container_width=True, key="dl_rewrite_txt")
            with col_dl2:
                st.download_button("⬇️ Download as .md", full_text.encode("utf-8"), "rewritten_resume.md", "text/markdown", use_container_width=True, key="dl_rewrite_md")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — RESUME vs JD MATCH
    # ══════════════════════════════════════════════════════════════════════════
    with tab_match:
        st.markdown("### 🎯 Deep Resume vs Job Description Match")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Uses FAISS semantic embeddings + keyword analysis for a comprehensive match report. Shows top 20 missing ATS keywords, section-by-section scores, and a prioritized improvement plan.</p>", unsafe_allow_html=True)

        if st.button("🎯 Run Deep Match Analysis", use_container_width=True, key="btn_match"):
            errors = []
            if "resume_file_bytes" not in st.session_state: errors.append("Upload your resume")
            if not jd_text.strip():                          errors.append("Paste the job description")
            for e in errors: st.error(f"❌ {e}")
            if not errors:
                try:
                    with st.spinner("🎯 Running semantic match analysis…"):
                        result = api_match(
                            st.session_state["resume_file_bytes"],
                            st.session_state["resume_filename"],
                            jd_text, provider, api_key,
                        )
                    st.session_state["match_result"] = result
                    st.success("✅ Match analysis complete!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "match_result" in st.session_state:
            r = st.session_state["match_result"]

            # Score overview
            col_overall, col_sem, col_kw = st.columns(3)
            with col_overall:
                render_score_card(r.get("overall_score", 0), "OVERALL MATCH")
            with col_sem:
                render_score_card(r.get("semantic_score", 0), "SEMANTIC")
            with col_kw:
                render_score_card(r.get("keyword_score", 0), "KEYWORD")

            # Section scores
            section_scores = r.get("section_scores", {})
            if section_scores:
                st.markdown("#### 📊 Section-wise Scores")
                for section, score in section_scores.items():
                    color = "#06D6A0" if score >= 70 else "#FFB347" if score >= 45 else "#FF6B8A"
                    col_l, col_r = st.columns([3, 1])
                    with col_l:
                        render_progress_bar(score, color)
                    with col_r:
                        st.markdown(f"<div style='text-align:right;color:{color};font-weight:700;'>{section.title()} {score}</div>", unsafe_allow_html=True)

            st.divider()

            # Skills breakdown
            col_match, col_miss = st.columns(2)
            with col_match:
                st.markdown('<div class="info-card"><div class="card-title success">✅ Matching Skills</div>', unsafe_allow_html=True)
                render_tags(r.get("skills_match", []), "green")
                st.markdown('</div>', unsafe_allow_html=True)
            with col_miss:
                st.markdown('<div class="info-card"><div class="card-title danger">❌ Missing Skills</div>', unsafe_allow_html=True)
                render_tags(r.get("missing_skills", []), "red")
                st.markdown('</div>', unsafe_allow_html=True)

            # Gap analysis
            col_tech, col_soft = st.columns(2)
            with col_tech:
                st.markdown('<div class="info-card"><div class="card-title amber">🔧 Missing Technologies</div>', unsafe_allow_html=True)
                render_tags(r.get("missing_technologies", []), "amber")
                st.markdown('</div>', unsafe_allow_html=True)
            with col_soft:
                st.markdown('<div class="info-card"><div class="card-title blue">🤝 Soft Skills Gap</div>', unsafe_allow_html=True)
                render_tags(r.get("soft_skills_gap", []), "blue")
                st.markdown('</div>', unsafe_allow_html=True)

            # Top missing keywords
            st.markdown("#### 🔑 Top 20 Missing ATS Keywords")
            render_tags(r.get("top_missing_keywords", []), "purple")

            st.divider()

            # Why score is low
            if r.get("why_score_low"):
                st.markdown("#### 📉 Why the Score is Low")
                st.markdown(f'<div class="weakness-item">{r["why_score_low"]}</div>', unsafe_allow_html=True)

            # Improvements
            st.markdown("#### 💡 Prioritized Improvement Plan")
            render_list(r.get("improvements", []), "suggestion-item")

            with st.expander("📋 Gap Details"):
                col_edu, col_exp = st.columns(2)
                with col_edu:
                    st.markdown("**Education Gap**")
                    st.info(r.get("education_gap", "N/A"))
                with col_exp:
                    st.markdown("**Experience Gap**")
                    st.info(r.get("experience_gap", "N/A"))
                st.markdown("**Projects Gap**")
                st.info(r.get("projects_gap", "N/A"))

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — RESUME TAILOR
    # ══════════════════════════════════════════════════════════════════════════
    with tab_tailor:
        st.markdown("### 🔧 AI Resume Tailoring Engine")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Tailors your resume specifically for this job. Reorders skills by JD priority, rewrites bullets to highlight relevant achievements, optimizes summary. <strong>Never invents fake experience.</strong></p>", unsafe_allow_html=True)

        if st.button("🔧 Tailor Resume for This Job", use_container_width=True, key="btn_tailor"):
            errors = []
            if "resume_file_bytes" not in st.session_state: errors.append("Upload your resume")
            if not jd_text.strip():                          errors.append("Paste the job description")
            for e in errors: st.error(f"❌ {e}")
            if not errors:
                try:
                    with st.spinner("🔧 Tailoring your resume for this role…"):
                        result = api_tailor(
                            st.session_state["resume_file_bytes"],
                            st.session_state["resume_filename"],
                            jd_text, provider, api_key,
                        )
                    st.session_state["tailor_result"] = result
                    st.success("✅ Tailoring complete!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "tailor_result" in st.session_state:
            r = st.session_state["tailor_result"]

            # Score comparison
            col_b, col_a = st.columns(2)
            with col_b:
                render_score_card(r.get("score_before", 0), "SCORE BEFORE")
            with col_a:
                render_score_card(r.get("score_after", 0), "SCORE AFTER")

            # Improvement delta
            delta = r.get("score_after", 0) - r.get("score_before", 0)
            if delta > 0:
                st.success(f"🚀 ATS score improved by **+{delta} points** after tailoring!")
            elif delta == 0:
                st.info("Score unchanged — resume was already well-matched.")

            st.divider()

            # Changes made
            changes = r.get("changes", [])
            st.markdown(f"#### 📝 {len(changes)} Tailoring Changes Made")
            for i, c in enumerate(changes, 1):
                section = c.get("section", "Resume")
                with st.expander(f"[{section}] Change {i}", expanded=(i <= 3)):
                    st.markdown(f'<div class="diff-original">🔴 <strong>Original:</strong> {c.get("original","")}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="diff-improved">🟢 <strong>Tailored:</strong> {c.get("tailored","")}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="diff-reason">💡 <strong>Why:</strong> {c.get("reason","")}</div>', unsafe_allow_html=True)

            st.divider()
            st.markdown("#### 📄 Full Tailored Resume")
            tailored_text = r.get("tailored_resume", "")
            st.code(tailored_text, language=None)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button("⬇️ Download .txt", tailored_text.encode("utf-8"), "tailored_resume.txt", "text/plain", use_container_width=True, key="dl_tailor_txt")
            with col_dl2:
                st.download_button("⬇️ Download .md", tailored_text.encode("utf-8"), "tailored_resume.md", "text/markdown", use_container_width=True, key="dl_tailor_md")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — COVER LETTER
    # ══════════════════════════════════════════════════════════════════════════
    with tab_cover:
        st.markdown("### ✉️ AI Cover Letter Generator")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Generates a personalized, professional cover letter using your actual resume achievements. Choose from 5 professional styles. <strong>No hallucinations.</strong></p>", unsafe_allow_html=True)

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            company_name = st.text_input("🏢 Company Name", placeholder="e.g. Google", key="cover_company")
            role         = st.text_input("💼 Role / Job Title", placeholder="e.g. Software Engineer", key="cover_role")
        with col_c2:
            style          = st.selectbox("✨ Writing Style", ["formal", "friendly", "startup", "corporate", "research"], key="cover_style")
            hiring_manager = st.text_input("👤 Hiring Manager (optional)", placeholder="e.g. John Smith", key="cover_hm")

        style_desc = {
            "formal": "Traditional, polished, respectful",
            "friendly": "Warm, approachable, personable",
            "startup": "Energetic, innovative, passionate",
            "corporate": "Results-focused, leadership-oriented",
            "research": "Academic, analytical, research-focused",
        }
        st.caption(f"📝 **{style.title()} style:** {style_desc[style]}")

        if st.button("✉️ Generate Cover Letter", use_container_width=True, key="btn_cover"):
            errors = []
            if "resume_file_bytes" not in st.session_state: errors.append("Upload your resume")
            if not jd_text.strip():    errors.append("Paste the job description")
            if not company_name:       errors.append("Enter the company name")
            if not role:               errors.append("Enter the job role")
            for e in errors: st.error(f"❌ {e}")
            if not errors:
                try:
                    with st.spinner(f"✉️ Writing your {style} cover letter…"):
                        result = api_cover_letter(
                            st.session_state["resume_file_bytes"],
                            st.session_state["resume_filename"],
                            jd_text, company_name, role, style,
                            hiring_manager or "Hiring Manager",
                            provider, api_key,
                        )
                    st.session_state["cover_result"] = result
                    st.success("✅ Cover letter generated!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "cover_result" in st.session_state:
            r = st.session_state["cover_result"]

            highlights = r.get("key_highlights", [])
            if highlights:
                st.markdown("#### 🌟 Key Selling Points Used")
                render_tags(highlights, "green")
                st.markdown("")

            st.markdown("#### 📄 Your Cover Letter")
            cover_text = r.get("cover_letter_text", "")
            st.markdown(f'<div class="cover-letter-box">{cover_text}</div>', unsafe_allow_html=True)

            st.markdown("")
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button("⬇️ Download .txt", cover_text.encode("utf-8"), "cover_letter.txt", "text/plain", use_container_width=True, key="dl_cover_txt")
            with col_dl2:
                md_text = r.get("cover_letter_markdown", cover_text)
                st.download_button("⬇️ Download .md", md_text.encode("utf-8"), "cover_letter.md", "text/markdown", use_container_width=True, key="dl_cover_md")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6 — INTERVIEW PREP
    # ══════════════════════════════════════════════════════════════════════════
    with tab_interview:
        st.markdown("### 🎤 AI Interview Question Generator")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Generates 25 targeted interview questions across 5 categories based on your resume and job description. Each question comes with the interviewer's reasoning and expected answer topics.</p>", unsafe_allow_html=True)

        col_r, col_d = st.columns(2)
        with col_r:
            int_role = st.text_input("💼 Role you're applying for", placeholder="e.g. ML Engineer", key="int_role")
        with col_d:
            difficulty = st.selectbox("🎯 Difficulty Level", ["easy", "medium", "hard"], index=1, key="int_diff")

        if st.button("🎤 Generate 25 Interview Questions", use_container_width=True, key="btn_interview"):
            errors = []
            if "resume_file_bytes" not in st.session_state: errors.append("Upload your resume")
            if not jd_text.strip():  errors.append("Paste the job description")
            if not int_role:         errors.append("Enter the role name")
            for e in errors: st.error(f"❌ {e}")
            if not errors:
                try:
                    with st.spinner(f"🎤 Generating {difficulty} questions for {int_role}…"):
                        result = api_interview_questions(
                            st.session_state["resume_file_bytes"],
                            st.session_state["resume_filename"],
                            jd_text, int_role, difficulty, provider, api_key,
                        )
                    st.session_state["interview_result"] = result
                    st.success("✅ 25 questions generated!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "interview_result" in st.session_state:
            r = st.session_state["interview_result"]
            categories = [
                ("technical",  "🔧 Technical Questions",  "primary"),
                ("behavioral", "💼 Behavioral Questions",  "amber"),
                ("projects",   "📁 Project Questions",     "green"),
                ("coding",     "💻 Coding Questions",      "blue"),
                ("followups",  "🔄 Follow-up Questions",   "danger"),
            ]

            for cat_key, cat_label, color_cls in categories:
                questions = r.get(cat_key, [])
                if not questions:
                    continue
                st.markdown(f"#### {cat_label}")
                for i, q in enumerate(questions, 1):
                    question_text = q.get("question", "")
                    why_asked     = q.get("why_asked", "")
                    topics        = q.get("expected_topics", [])

                    with st.expander(f"Q{i}. {question_text[:80]}{'…' if len(question_text) > 80 else ''}"):
                        st.markdown(f"**Question:** {question_text}")
                        if why_asked:
                            st.markdown(f"<div class='question-why'>🤔 <em>Why asked: {why_asked}</em></div>", unsafe_allow_html=True)
                        if topics:
                            st.markdown("**Expected Answer Topics:**")
                            render_tags(topics, color_cls if color_cls not in ("danger",) else "red")
                st.markdown("")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 7 — INTERVIEW EVALUATOR
    # ══════════════════════════════════════════════════════════════════════════
    with tab_evaluate:
        st.markdown("### 📝 AI Interview Answer Evaluator")
        st.markdown("<p style='color:#A0A0C0;font-size:0.9rem;'>Evaluates your interview answer on 7 dimensions. Get a detailed score, strengths, weaknesses, and an ideal model answer to learn from.</p>", unsafe_allow_html=True)

        eval_question = st.text_area("❓ Interview Question", height=80, placeholder="e.g. Tell me about a challenging project you worked on and how you solved it.", key="eval_q")
        eval_answer   = st.text_area("💬 Your Answer", height=150, placeholder="Type your answer here…", key="eval_a")

        # Need resume text for context
        if "resume_text_for_chat" not in st.session_state and "resume_file_bytes" in st.session_state:
            try:
                text = api_extract(st.session_state["resume_file_bytes"], st.session_state["resume_filename"])
                st.session_state["resume_text_for_chat"] = text
            except Exception:
                pass

        if st.button("📝 Evaluate My Answer", use_container_width=True, key="btn_evaluate"):
            errors = []
            if not eval_question.strip(): errors.append("Enter the interview question")
            if not eval_answer.strip():   errors.append("Enter your answer")
            for e in errors: st.error(f"❌ {e}")
            if not errors:
                resume_ctx = st.session_state.get("resume_text_for_chat", "")
                try:
                    with st.spinner("📝 Evaluating your answer…"):
                        result = api_evaluate(
                            eval_question, eval_answer,
                            resume_ctx, jd_text,
                            provider, api_key,
                        )
                    st.session_state["eval_result"] = result
                    st.success("✅ Evaluation complete!")
                except Exception as e:
                    st.error(f"❌ {e}")

        if "eval_result" in st.session_state:
            r = st.session_state["eval_result"]
            overall = r.get("overall_score", 0)

            # Overall score
            render_score_card(overall, "INTERVIEW")

            # Dimension scores
            st.markdown("#### 📊 Score Breakdown")
            dimensions = [
                ("Technical Accuracy", r.get("technical_accuracy", 0)),
                ("Communication",      r.get("communication", 0)),
                ("Confidence",         r.get("confidence", 0)),
                ("Grammar",            r.get("grammar", 0)),
                ("Completeness",       r.get("completeness", 0)),
                ("Problem Solving",    r.get("problem_solving", 0)),
                ("Depth of Knowledge", r.get("depth", 0)),
            ]
            for label, score in dimensions:
                render_eval_bar(label, score)

            st.divider()

            col_str, col_wk = st.columns(2)
            with col_str:
                st.markdown('<div class="info-card"><div class="card-title success">💪 Strengths</div>', unsafe_allow_html=True)
                render_list(r.get("strengths", []), "strength-item")
                st.markdown('</div>', unsafe_allow_html=True)
            with col_wk:
                st.markdown('<div class="info-card"><div class="card-title danger">⚠️ Weaknesses</div>', unsafe_allow_html=True)
                render_list(r.get("weaknesses", []), "weakness-item")
                st.markdown('</div>', unsafe_allow_html=True)

            # Better answer
            st.markdown("#### 💬 Your Improved Answer")
            better = r.get("better_answer", "")
            st.markdown(f'<div class="strength-item">{better}</div>', unsafe_allow_html=True)

            # Ideal answer
            st.markdown("#### 🌟 Ideal Answer (Model Response)")
            ideal = r.get("ideal_answer", "")
            st.markdown(f'<div class="suggestion-item">{ideal}</div>', unsafe_allow_html=True)

            # Study topics
            st.markdown("#### 📚 Topics to Study")
            render_tags(r.get("study_topics", []), "purple")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 8 — CHAT WITH RESUME
    # ══════════════════════════════════════════════════════════════════════════
    with tab_chat:
        if "resume_file_bytes" not in st.session_state:
            st.markdown("""
            <div class="chat-welcome">
                <div style='font-size:3rem;margin-bottom:1rem;'>📄</div>
                <div style='font-family:Outfit,sans-serif;font-size:1.25rem;font-weight:700;color:#EEEEFF;margin-bottom:0.5rem;'>Resume Not Uploaded</div>
                <div style='color:#9090B8;font-size:0.92rem;line-height:1.7;max-width:400px;margin:0 auto;'>
                    Upload your resume at the top of this page first. The AI assistant will be ready once it reads your document.
                </div>
            </div>""", unsafe_allow_html=True)
            st.stop()

        if "resume_text_for_chat" not in st.session_state:
            with st.spinner("📄 Reading your resume…"):
                try:
                    text = api_extract(st.session_state["resume_file_bytes"], st.session_state["resume_filename"])
                    st.session_state["resume_text_for_chat"] = text
                except Exception as e:
                    st.error(f"❌ Could not read resume: {e}")
                    st.stop()

        resume_text = st.session_state["resume_text_for_chat"]
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        # Header
        col_title, col_actions = st.columns([3, 1])
        with col_title:
            st.markdown("""
            <div style='display:flex;align-items:center;gap:0.9rem;padding:0.5rem 0;'>
                <div style='width:46px;height:46px;border-radius:50%;background:linear-gradient(135deg,#7C6FFF,#06D6A0);display:flex;align-items:center;justify-content:center;font-size:1.3rem;flex-shrink:0;box-shadow:0 0 0 6px rgba(124,111,255,0.12),0 4px 20px rgba(124,111,255,0.3);'>🤖</div>
                <div>
                    <div style='font-family:Outfit,sans-serif;font-size:1.1rem;font-weight:700;color:#EEEEFF;'>Resume AI Assistant</div>
                    <div style='font-size:0.75rem;color:#06D6A0;font-weight:600;'>● Online · Context-aware · Conversation memory</div>
                </div>
            </div>""", unsafe_allow_html=True)

        with col_actions:
            if st.session_state["chat_history"] and st.button("🗑️ Clear", key="clear_chat"):
                st.session_state["chat_history"] = []
                st.rerun()

        # Welcome / suggestion chips for empty state
        if not st.session_state["chat_history"]:
            fname = st.session_state.get("resume_filename", "your resume")
            st.markdown(f"""
            <div class="chat-welcome">
                <div style='font-size:2.5rem;margin-bottom:0.8rem;'>🤖</div>
                <div style='font-family:Outfit,sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:0.4rem;'>Hi! I've read <em>{fname}</em></div>
                <div style='color:#9090B8;font-size:0.9rem;line-height:1.7;max-width:420px;margin:0 auto;'>
                    Ask me anything — skill gaps, ATS tips, interview prep, rewrites.
                </div>
            </div>""", unsafe_allow_html=True)

            suggestions = [
                ("🎯", "What are my top 3 strongest skills?"),
                ("⚠️", "What critical skills am I missing?"),
                ("📝", "Rewrite my professional summary"),
                ("🔑", "What ATS keywords should I add?"),
                ("💼", "Am I ready for a senior-level role?"),
                ("🚀", "How can I stand out from other applicants?"),
            ]
            cols = st.columns(3)
            for i, (icon, text) in enumerate(suggestions):
                with cols[i % 3]:
                    st.markdown('<div class="chat-suggestion-btn">', unsafe_allow_html=True)
                    if st.button(f"{icon} {text}", key=f"suggest_{i}", use_container_width=True):
                        st.session_state["chat_prefill"] = text
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

        # Chat history
        for msg in st.session_state["chat_history"]:
            avatar = "👤" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

        # Quick replies
        if len(st.session_state["chat_history"]) >= 2:
            quick_replies = ["Tell me more", "Give an example", "How do I fix this?", "What's most important?", "Any other suggestions?"]
            cols = st.columns(5)
            for j, qr in enumerate(quick_replies):
                with cols[j]:
                    st.markdown('<div class="chat-suggestion-btn">', unsafe_allow_html=True)
                    if st.button(qr, key=f"qr_{j}", use_container_width=True):
                        st.session_state["chat_prefill"] = qr
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

        # Chat input
        prefill     = st.session_state.pop("chat_prefill", None)
        user_input  = st.chat_input("Ask anything about your resume — skills, gaps, improvements…")
        if prefill and not user_input:
            user_input = prefill

        if user_input:
            st.session_state["chat_history"].append({"role": "user", "content": user_input})
            with st.chat_message("user", avatar="👤"):
                st.markdown(user_input)

            history_for_api = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["chat_history"][:-1][-8:]
            ]

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking…"):
                    try:
                        result = api_chat(resume_text, user_input, history_for_api, provider, api_key, top_k)
                        answer = result.get("answer", "Sorry, I couldn't generate a response.")
                    except Exception as e:
                        answer = f"❌ Error: {e}"
                st.markdown(answer)

            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
