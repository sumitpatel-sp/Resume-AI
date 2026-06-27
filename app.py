"""
app.py — AI Resume Analyzer & Optimizer (Streamlit Frontend)

All backend tasks (analyze, optimize, chat) are handled by
the FastAPI server (api.py). This file only does UI + HTTP calls.

Run order:
  1. uvicorn api:app --reload --port 8000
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


# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI BASE URL
# ══════════════════════════════════════════════════════════════════════════════

API_BASE_URL = f"http://{API_HOST if API_HOST != '0.0.0.0' else '127.0.0.1'}:{API_PORT}"


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

:root {
    --primary: #6C63FF;
    --primary-light: #8B85FF;
    --primary-dark: #4B44CC;
    --bg-dark: #0F0F1A;
    --bg-card: #1A1A2E;
    --border: rgba(108, 99, 255, 0.2);
    --text-primary: #F0F0FF;
    --text-secondary: #A0A0C0;
    --success: #00D4AA;
    --warning: #FFB347;
    --danger: #FF6584;
}
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg-dark) !important;
    color: var(--text-primary) !important;
}
#MainMenu, footer, header { visibility: hidden; }
.main .block-container { padding: 1.5rem 2rem !important; max-width: 1300px !important; }

.hero-header {
    background: linear-gradient(135deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
    border: 1px solid var(--border); border-radius: 20px;
    padding: 2.5rem 3rem; margin-bottom: 2rem;
    position: relative; overflow: hidden;
}
.hero-header::before {
    content: ''; position: absolute; top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(108,99,255,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Outfit', sans-serif; font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #00D4AA);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem 0;
}
.hero-subtitle { color: var(--text-secondary); font-size: 1.05rem; margin: 0; }
.hero-badge {
    display: inline-block; background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.4); color: var(--primary-light);
    padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.75rem;
    font-weight: 600; letter-spacing: 0.05em; margin-bottom: 1rem; text-transform: uppercase;
}

.api-status-ok  { background: rgba(0,212,170,0.1);  border: 1px solid rgba(0,212,170,0.3);  color: #00D4AA; padding: 0.4rem 0.8rem; border-radius: 8px; font-size: 0.8rem; font-weight: 600; }
.api-status-err { background: rgba(255,101,132,0.1); border: 1px solid rgba(255,101,132,0.3); color: #FF6584; padding: 0.4rem 0.8rem; border-radius: 8px; font-size: 0.8rem; font-weight: 600; }

.score-card {
    background: linear-gradient(135deg, #1A1A2E, #16213E);
    border: 1px solid var(--border); border-radius: 16px;
    padding: 2rem; text-align: center; margin-bottom: 1.5rem;
}
.score-circle {
    width: 140px; height: 140px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 2.8rem; font-weight: 800;
    font-family: 'Outfit', sans-serif; margin: 0.5rem auto;
}
.score-high { background: conic-gradient(#00D4AA 0%, rgba(0,212,170,0.15) 100%); color: #00D4AA; box-shadow: 0 0 40px rgba(0,212,170,0.3); }
.score-mid  { background: conic-gradient(#FFB347 0%, rgba(255,179,71,0.15) 100%);  color: #FFB347; box-shadow: 0 0 40px rgba(255,179,71,0.3); }
.score-low  { background: conic-gradient(#FF6584 0%, rgba(255,101,132,0.15) 100%); color: #FF6584; box-shadow: 0 0 40px rgba(255,101,132,0.3); }

.info-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 1.25rem 1.5rem; margin-bottom: 1rem;
    transition: border-color 0.2s, transform 0.2s;
}
.info-card:hover { border-color: rgba(108,99,255,0.5); transform: translateY(-2px); }
.card-title { font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.75rem; }
.card-title.success { color: var(--success); }
.card-title.danger  { color: var(--danger); }
.card-title.primary { color: var(--primary-light); }

.tag-container { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.tag { display: inline-block; padding: 0.3rem 0.7rem; border-radius: 20px; font-size: 0.78rem; font-weight: 500; border: 1px solid transparent; }
.tag-green { background: rgba(0,212,170,0.12);  border-color: rgba(0,212,170,0.35);  color: #00D4AA; }
.tag-red   { background: rgba(255,101,132,0.12); border-color: rgba(255,101,132,0.35); color: #FF6584; }

.suggestion-item { background: rgba(108,99,255,0.06); border-left: 3px solid var(--primary); padding: 0.6rem 1rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem; font-size: 0.9rem; }
.strength-item   { background: rgba(0,212,170,0.06);  border-left: 3px solid var(--success); padding: 0.6rem 1rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem; font-size: 0.9rem; }
.weakness-item   { background: rgba(255,101,132,0.06); border-left: 3px solid var(--danger);  padding: 0.6rem 1rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem; font-size: 0.9rem; }

section[data-testid="stSidebar"] { background: var(--bg-card) !important; border-right: 1px solid var(--border) !important; }

.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; background: transparent; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { background: transparent; border-radius: 10px 10px 0 0; padding: 0.6rem 1.5rem; font-size: 0.9rem; font-weight: 500; color: var(--text-secondary); border: 1px solid transparent; border-bottom: none; }
.stTabs [aria-selected="true"] { background: var(--bg-card) !important; color: var(--primary-light) !important; border-color: var(--border) !important; }

.stButton > button {
    background: linear-gradient(135deg, var(--primary), var(--primary-dark)) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important; font-weight: 600 !important;
    width: 100%; transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--primary-light), var(--primary)) !important;
    transform: translateY(-1px) !important; box-shadow: 0 4px 20px rgba(108,99,255,0.4) !important;
}
.stFileUploader { background: var(--bg-card) !important; border: 2px dashed var(--border) !important; border-radius: 12px !important; padding: 1rem !important; }
hr { border-color: var(--border) !important; }
.stTextArea textarea { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: 10px !important; color: var(--text-primary) !important; font-size: 0.85rem !important; }
.stAlert { border-radius: 10px !important; border: 1px solid var(--border) !important; }

/* ── ChatGPT-style chat bubbles ─────────────────────────────── */
.chat-container { display: flex; flex-direction: column; gap: 0.75rem; padding: 1rem 0; }
.chat-bubble-user { background: rgba(108,99,255,0.15); border: 1px solid rgba(108,99,255,0.3); border-radius: 18px 18px 4px 18px; padding: 0.8rem 1.1rem; margin-left: 10%; font-size: 0.92rem; }
.chat-bubble-ai   { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 18px 18px 18px 4px; padding: 0.8rem 1.1rem; margin-right: 10%; font-size: 0.92rem; }
.chat-suggestion-btn button { background: rgba(108,99,255,0.08) !important; border: 1px solid rgba(108,99,255,0.3) !important; color: var(--text-secondary) !important; font-size: 0.8rem !important; padding: 0.4rem 0.8rem !important; border-radius: 20px !important; width: auto !important; }
.chat-suggestion-btn button:hover { background: rgba(108,99,255,0.2) !important; color: var(--primary-light) !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# API CLIENT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def check_api_health() -> bool:
    """Ping FastAPI health endpoint."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def api_analyze(
    file_bytes: bytes,
    filename: str,
    job_description: str,
    provider: str,
    api_key: str,
    top_k: int,
) -> Dict[str, Any]:
    """POST /analyze — returns analysis dict."""
    response = requests.post(
        f"{API_BASE_URL}/analyze",
        data={
            "job_description": job_description,
            "provider": provider,
            "api_key": api_key,
            "top_k": top_k,
        },
        files={"resume_file": (filename, file_bytes, "application/octet-stream")},
        timeout=300,  # 5 min — first request downloads the embedding model (~130MB)
    )
    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    return response.json()


def api_optimize(
    file_bytes: bytes,
    filename: str,
    job_description: str,
    provider: str,
    api_key: str,
    top_k: int,
) -> Dict[str, Any]:
    """POST /optimize — returns structured optimization dict."""
    response = requests.post(
        f"{API_BASE_URL}/optimize",
        data={
            "job_description": job_description,
            "provider": provider,
            "api_key": api_key,
            "top_k": top_k,
        },
        files={"resume_file": (filename, file_bytes, "application/octet-stream")},
        timeout=180,  # slightly longer — LLM generates more structured output now
    )
    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    return response.json()


def api_chat(
    resume_text: str,
    message: str,
    history: List[Dict],
    provider: str,
    api_key: str,
    top_k: int,
) -> Dict[str, Any]:
    """POST /chat — returns answer string."""
    response = requests.post(
        f"{API_BASE_URL}/chat",
        json={
            "resume_text": resume_text,
            "message": message,
            "history": history,
            "provider": provider,
            "api_key": api_key,
            "top_k": top_k,
        },
        timeout=180,
    )
    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    return response.json()


def api_extract(file_bytes: bytes, filename: str) -> str:
    """POST /extract — upload resume file, get back plain text."""
    response = requests.post(
        f"{API_BASE_URL}/extract",
        files={"resume_file": (filename, file_bytes, "application/octet-stream")},
        timeout=60,
    )
    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    return response.json().get("text", "")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> Dict[str, Any]:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 1rem 0;'>
            <div style='font-size: 2.5rem;'>🧠</div>
            <div style='font-family: Outfit; font-weight: 700; font-size: 1.1rem;
                        background: linear-gradient(135deg, #6C63FF, #00D4AA);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                Resume AI
            </div>
            <div style='color: #A0A0C0; font-size: 0.7rem; margin-top: 0.2rem;'>
                v{} · FastAPI + Streamlit
            </div>
        </div>
        """.format(APP_VERSION), unsafe_allow_html=True)

        st.divider()

        # ── API Server Status ──
        st.markdown("**🔌 API Server**")
        api_ok = check_api_health()
        if api_ok:
            st.markdown(
                f"<div class='api-status-ok'>✅ Connected — {API_BASE_URL}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='api-status-err'>❌ Offline — {API_BASE_URL}</div>",
                unsafe_allow_html=True,
            )
            st.warning(
                "FastAPI server is not running.\n\n"
                "Start it with:\n```\nuvicorn main:app --reload --port 8000\n```",
            )

        st.divider()

        # ── Provider Selector ──
        st.markdown("**🤖 LLM Provider**")
        provider_options = ["gemini", "openai", "huggingface"]
        provider_labels  = {
            "gemini":      "🌟 Google Gemini (Free)",
            "openai":      "🟢 OpenAI GPT",
            "huggingface": "🤗 HuggingFace (Free)",
        }
        provider = st.selectbox(
            "Select provider",
            options=provider_options,
            index=provider_options.index(DEFAULT_LLM_PROVIDER)
                  if DEFAULT_LLM_PROVIDER in provider_options else 0,
            format_func=lambda x: provider_labels[x],
            label_visibility="collapsed",
        )

        model_map = {"gemini": GEMINI_MODEL, "openai": OPENAI_MODEL, "huggingface": HUGGINGFACE_MODEL}
        key_map   = {"gemini": GOOGLE_API_KEY, "openai": OPENAI_API_KEY, "huggingface": HUGGINGFACE_API_KEY}
        model   = model_map[provider]
        api_key = key_map[provider]

        key_color = "#00D4AA" if api_key else "#FF6584"
        key_label = "✅ Key loaded" if api_key else "❌ Key missing"

        st.markdown(f"""
        <div style='background:rgba(108,99,255,0.08); border:1px solid rgba(108,99,255,0.25);
                    border-radius:10px; padding:0.75rem 1rem; font-size:0.82rem; margin-top:0.5rem;'>
            <div style='color:#8B85FF; font-weight:600;'>{provider_labels[provider]}</div>
            <div style='color:#A0A0C0; margin-top:0.2rem; font-size:0.75rem;'>{model}</div>
            <div style='color:{key_color}; margin-top:0.3rem; font-size:0.75rem;'>{key_label}</div>
        </div>
        """, unsafe_allow_html=True)

        if provider == "huggingface":
            st.info("🤗 Get your free key at huggingface.co/settings/tokens", icon="ℹ️")

        st.divider()

        st.markdown("**⚙️ RAG Settings**")
        top_k = st.slider("Context chunks (top-k)", min_value=1, max_value=10, value=TOP_K_RETRIEVAL)

        st.divider()

        with st.expander("📖 How to use"):
            st.markdown("""
            1. Start **FastAPI** server first
            2. **Select LLM provider** in sidebar
            3. **Upload your resume** (PDF or DOCX)
            4. **Paste the job description**
            5. Click **Analyze Resume** → score + gap analysis
            6. Go to **Optimize** tab → rewrite resume
            7. Go to **Chat** tab → ask follow-up questions
            """)

        st.divider()
        st.markdown(
            f"<div style='color:#A0A0C0; font-size:0.7rem; text-align:center;'>"
            f"AI Resume Analyzer · {APP_VERSION}</div>",
            unsafe_allow_html=True,
        )

    return {"provider": provider, "api_key": api_key, "top_k": top_k, "api_ok": api_ok}


# ══════════════════════════════════════════════════════════════════════════════
# UI COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

def render_score_card(score: int):
    if score >= 70:   css_class, label = "score-high", "Great Match! 🎉"
    elif score >= 45: css_class, label = "score-mid",  "Moderate Match ⚡"
    else:             css_class, label = "score-low",  "Needs Work 🔧"
    color = '#00D4AA' if score >= 70 else '#FFB347' if score >= 45 else '#FF6584'
    st.markdown(f"""
    <div class="score-card">
        <div class="score-label" style="color:var(--text-secondary);font-size:0.85rem;text-transform:uppercase;letter-spacing:0.1em;">ATS MATCH SCORE</div>
        <div class="score-circle {css_class}">{score}</div>
        <div style="font-size:0.75rem;margin-top:0.5rem;color:var(--text-secondary);">out of 100</div>
        <div style="margin-top:0.75rem;font-size:1rem;font-weight:600;color:{color}">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_skill_tags(skills: list, tag_type: str = "green"):
    if not skills:
        st.markdown("<span style='color:#A0A0C0;font-size:0.85rem;'>None identified</span>", unsafe_allow_html=True)
        return
    tags = "".join(f'<span class="tag tag-{tag_type}">{s}</span>' for s in skills)
    st.markdown(f'<div class="tag-container">{tags}</div>', unsafe_allow_html=True)


def render_list_items(items: list, item_class: str = "suggestion-item"):
    if not items:
        st.markdown("<span style='color:#A0A0C0;font-size:0.85rem;'>None identified</span>", unsafe_allow_html=True)
        return
    st.markdown("".join(f'<div class="{item_class}">• {item}</div>' for item in items), unsafe_allow_html=True)


def render_kb_guidance(result: Dict[str, Any]):
    """
    Show the knowledge-base guidance panel:
      - Detected target role (badge)
      - Retrieved resume writing tips used for this analysis
      - Role-specific keywords to add

    This is shown as a collapsible expander so it doesn't clutter the main results.
    """
    target_role = result.get("target_role", "")
    guidance    = result.get("retrieved_guidance", [])

    # Don't show the section at all if backend didn't return anything
    if not target_role and not guidance:
        return

    with st.expander(f"🧠 Role Guidance Used  —  Detected Role: {target_role or 'Unknown'}", expanded=False):
        # Row 1: detected role badge
        if target_role:
            st.markdown(
                f"<div style='margin-bottom:0.8rem;'>"
                f"<span style='background:rgba(108,99,255,0.15);border:1px solid rgba(108,99,255,0.4);"
                f"color:#8B85FF;padding:0.3rem 1rem;border-radius:20px;font-size:0.85rem;"
                f"font-weight:600;'>Detected Role: {target_role}</span></div>",
                unsafe_allow_html=True,
            )

        # Row 2: guidance tips list
        if guidance:
            st.markdown(
                "<div style='color:#A0A0C0;font-size:0.8rem;font-weight:600;"
                "text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.4rem;'>"
                "Resume Tips Applied</div>",
                unsafe_allow_html=True,
            )
            for tip in guidance:
                st.markdown(
                    f"<div style='background:rgba(108,99,255,0.06);border-left:3px solid #6C63FF;"
                    f"padding:0.5rem 1rem;border-radius:0 8px 8px 0;margin-bottom:0.4rem;"
                    f"font-size:0.86rem;'>{tip}</div>",
                    unsafe_allow_html=True,
                )


def render_analysis_results(result: Dict[str, Any]):
    score       = result.get("score", 0)
    matching    = result.get("matching_skills", [])
    missing     = result.get("missing_skills", [])
    strengths   = result.get("strengths", [])
    weaknesses  = result.get("weaknesses", [])
    suggestions = result.get("suggestions", [])

    # Show which model was used
    if result.get("provider_used"):
        st.caption(f"🤖 Analyzed by **{result['provider_used']}** · `{result.get('model_used', '')}`")

    col_score, col_stats = st.columns([1, 2])
    with col_score:
        render_score_card(score)
    with col_stats:
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("✅ Matching", len(matching))
        with c2: st.metric("❌ Missing",  len(missing))
        with c3: st.metric("💡 Tips",     len(suggestions))
        st.markdown("**Score Breakdown**")
        bar_color = "#00D4AA" if score >= 70 else "#FFB347" if score >= 45 else "#FF6584"
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.05);border-radius:10px;height:12px;overflow:hidden;margin:0.5rem 0;">
            <div style="width:{score}%;height:100%;background:linear-gradient(90deg,{bar_color},{bar_color}88);border-radius:10px;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#A0A0C0;">
            <span>0</span><span>50</span><span>100</span>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    col_match, col_miss = st.columns(2)
    with col_match:
        st.markdown('<div class="info-card"><div class="card-title success">✅ Matching Skills</div>', unsafe_allow_html=True)
        render_skill_tags(matching, "green")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_miss:
        st.markdown('<div class="info-card"><div class="card-title danger">❌ Missing Skills</div>', unsafe_allow_html=True)
        render_skill_tags(missing, "red")
        st.markdown('</div>', unsafe_allow_html=True)

    col_str, col_weak = st.columns(2)
    with col_str:
        st.markdown('<div class="info-card"><div class="card-title success">💪 Strengths</div>', unsafe_allow_html=True)
        render_list_items(strengths, "strength-item")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_weak:
        st.markdown('<div class="info-card"><div class="card-title danger">⚠️ Weaknesses</div>', unsafe_allow_html=True)
        render_list_items(weaknesses, "weakness-item")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="info-card"><div class="card-title primary">💡 Suggestions</div>', unsafe_allow_html=True)
    render_list_items(suggestions, "suggestion-item")
    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("🔍 View raw JSON"):
        st.json(result)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    config   = render_sidebar()
    provider = config["provider"]
    api_key  = config["api_key"]
    top_k    = config["top_k"]
    api_ok   = config["api_ok"]

    # ── Hero Header ──
    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">&#128640; FastAPI + Streamlit &middot; RAG-Powered &middot; Gemini &middot; OpenAI &middot; HuggingFace</div>
        <div class="hero-title">AI Resume Analyzer &amp; Optimizer</div>
        <div class="hero-subtitle">
            Upload your resume, paste a job description, and let AI analyze your match score,
            identify skill gaps, and download a professionally optimized PDF resume.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Block everything if API is down ──
    if not api_ok:
        st.error(
            "❌ Cannot connect to the FastAPI backend.\n\n"
            "Please start it in a separate terminal:\n"
            "```\nuvicorn main:app --reload --port 8000\n```"
        )
        st.stop()

    # ── Block if API key missing ──
    if not api_key:
        key_env = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY", "huggingface": "HUGGINGFACE_API_KEY"}.get(provider, "API_KEY")
        st.error(f"❌ No API key found for **{provider}**. Add `{key_env}=your_key_here` to your `.env` file and restart.")
        st.stop()

    # ── Input Section ──
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 📄 Upload Resume")
        uploaded_file = st.file_uploader(
            "Upload", type=["pdf", "docx"], label_visibility="collapsed",
        )
        if uploaded_file:
            st.success(f"✅ Loaded: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")
            # Store file bytes in session so we can re-send to API across tabs
            file_bytes = uploaded_file.read()
            st.session_state["resume_file_bytes"] = file_bytes
            st.session_state["resume_filename"]   = uploaded_file.name
            # Also store plain text for the chat tab (extract via API is stateless)
            # We store the raw bytes and filename; API extracts text each time
            with st.expander("📋 Preview file info"):
                st.caption(f"File: `{uploaded_file.name}` · {len(file_bytes) / 1024:.1f} KB")

    with col_right:
        st.markdown("### 💼 Job Description")
        jd_text = st.text_area(
            "JD", height=200,
            placeholder="Paste the full job description here...",
            label_visibility="collapsed",
        )
        if jd_text:
            st.caption(f"📊 {len(jd_text.split())} words · {len(jd_text)} characters")

    st.divider()

    tab_analyze, tab_optimize, tab_chat = st.tabs([
        "🔍  Analyze Resume",
        "✨  Optimize Resume",
        "💬  Chat with Resume",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — ANALYZE
    # ══════════════════════════════════════════════════════════════════════════
    with tab_analyze:
        st.markdown("### 🔍 Resume Analysis")
        st.markdown(
            "<p style='color:#A0A0C0;font-size:0.9rem;'>"
            "AI analyzes your resume against the job description via the FastAPI backend."
            "</p>", unsafe_allow_html=True,
        )

        if st.button("🚀 Analyze Resume", use_container_width=True, key="btn_analyze"):
            errors = []
            if "resume_file_bytes" not in st.session_state:
                errors.append("Please upload your resume (PDF or DOCX)")
            if not jd_text or not jd_text.strip():
                errors.append("Please paste the job description")
            if errors:
                for e in errors: st.error(f"❌ {e}")
                st.stop()

            try:
                with st.spinner("🤖 Sending to FastAPI → analyzing with AI..."):
                    result = api_analyze(
                        file_bytes      = st.session_state["resume_file_bytes"],
                        filename        = st.session_state["resume_filename"],
                        job_description = jd_text,
                        provider        = provider,
                        api_key         = api_key,
                        top_k           = top_k,
                    )
                st.session_state["analysis_result"] = result
                st.success("✅ Analysis complete!")

            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")
                with st.expander("Error details"):
                    import traceback; st.code(traceback.format_exc())
                st.stop()

        if "analysis_result" in st.session_state:
            render_analysis_results(st.session_state["analysis_result"])
            # Show KB guidance panel below the main results
            render_kb_guidance(st.session_state["analysis_result"])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — OPTIMIZE (Resume Optimization)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_optimize:
        st.markdown("### ✨ Resume Optimization")
        st.markdown(
            "<p style='color:#A0A0C0;font-size:0.9rem;'>"
            "AI analyzes your resume and generates structured improvements — "
            "rewritten bullets, keyword suggestions, a better summary, and a full optimized version."
            "</p>", unsafe_allow_html=True,
        )

        if st.button("✨ Optimize My Resume", use_container_width=True, key="btn_optimize"):
            errors = []
            if "resume_file_bytes" not in st.session_state: errors.append("Upload your resume above")
            if not jd_text or not jd_text.strip():           errors.append("Paste the job description above")
            if errors:
                for e in errors: st.error(f"❌ {e}")
                st.stop()

            try:
                with st.spinner("✨ Sending to FastAPI → generating optimization..."):
                    result = api_optimize(
                        file_bytes      = st.session_state["resume_file_bytes"],
                        filename        = st.session_state["resume_filename"],
                        job_description = jd_text,
                        provider        = provider,
                        api_key         = api_key,
                        top_k           = top_k,
                    )
                st.session_state["optimization_result"] = result
                st.success("✅ Optimization complete!")

            except Exception as e:
                st.error(f"❌ Optimization failed: {str(e)}")
                with st.expander("Error details"):
                    import traceback; st.code(traceback.format_exc())
                st.stop()

        # ── Display results if available ──
        if "optimization_result" in st.session_state:
            opt = st.session_state["optimization_result"]

            if opt.get("provider_used"):
                st.caption(f"🤖 Optimized by **{opt['provider_used']}** · `{opt.get('model_used', '')}`")

            # Show KB guidance panel right after the provider caption
            render_kb_guidance(opt)

            st.divider()

            # ── Section 1: Rewritten Project Bullets ──────────────────────────
            st.markdown("#### 📝 Rewritten Project Bullets")
            st.markdown(
                "<p style='color:#A0A0C0;font-size:0.85rem;'>Same facts — improved wording, stronger verbs, better ATS alignment.</p>",
                unsafe_allow_html=True,
            )

            bullets = opt.get("rewritten_bullets", [])
            if bullets:
                for i, b in enumerate(bullets, 1):
                    original  = b.get("original", "").strip()
                    optimized = b.get("optimized", "").strip()
                    if not original and not optimized:
                        continue
                    with st.expander(f"Bullet {i}: {original[:80]}{'...' if len(original) > 80 else ''}", expanded=(i <= 3)):
                        col_orig, col_opt = st.columns(2)
                        with col_orig:
                            st.markdown("**🔴 Original**")
                            st.markdown(
                                f"<div style='background:rgba(255,101,132,0.08);border-left:3px solid #FF6584;"
                                f"padding:0.6rem 1rem;border-radius:0 8px 8px 0;font-size:0.88rem;'>{original}</div>",
                                unsafe_allow_html=True,
                            )
                        with col_opt:
                            st.markdown("**🟢 Optimized**")
                            st.markdown(
                                f"<div style='background:rgba(0,212,170,0.08);border-left:3px solid #00D4AA;"
                                f"padding:0.6rem 1rem;border-radius:0 8px 8px 0;font-size:0.88rem;'>{optimized}</div>",
                                unsafe_allow_html=True,
                            )
            else:
                st.info("No bullet points were extracted. The LLM may not have found clear bullet lines in your resume.")

            st.divider()

            # ── Section 2: Keyword Suggestions ────────────────────────────────
            st.markdown("#### 🔑 Keywords to Emphasize in Your Resume")
            st.markdown(
                "<p style='color:#A0A0C0;font-size:0.85rem;'>These keywords appear in the job description "
                "and should be reflected in your resume (where truthful and relevant).</p>",
                unsafe_allow_html=True,
            )

            keywords = opt.get("keyword_suggestions", [])
            if keywords:
                # Display keywords as colored tags
                tags_html = "".join(
                    f'<span style="background:rgba(108,99,255,0.15);border:1px solid rgba(108,99,255,0.4);'
                    f'color:#8B85FF;padding:0.3rem 0.8rem;border-radius:20px;font-size:0.82rem;'
                    f'font-weight:500;display:inline-block;margin:0.2rem;">{kw}</span>'
                    for kw in keywords
                )
                st.markdown(f'<div style="display:flex;flex-wrap:wrap;gap:0.2rem;">{tags_html}</div>', unsafe_allow_html=True)
            else:
                st.info("No keyword suggestions generated.")

            st.divider()

            # ── Section 3: Summary / Resume Improvement Suggestion ────────────
            st.markdown("#### 💬 Summary / Objective Suggestion")
            summary_sugg = opt.get("summary_suggestion", "").strip()
            if summary_sugg:
                st.markdown(
                    f"<div style='background:rgba(108,99,255,0.08);border-left:3px solid #6C63FF;"
                    f"padding:0.8rem 1.2rem;border-radius:0 10px 10px 0;font-size:0.9rem;line-height:1.6;'>"
                    f"{summary_sugg}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("No summary suggestion generated.")

            st.divider()

            # ── Section 4: Full Optimized Resume Text ─────────────────────────
            st.markdown("#### 📄 Full Optimized Resume Text")
            st.markdown(
                "<p style='color:#A0A0C0;font-size:0.85rem;'>Fully rewritten version of your resume. "
                "Copy the text below or download it as a .txt file.</p>",
                unsafe_allow_html=True,
            )

            full_text = opt.get("optimized_resume_text", "").strip()

            # Show the resume as a read-only code block (clean and readable)
            st.code(full_text, language=None)

            # Simple download button — no editing needed
            col_dl, col_reopt = st.columns(2)
            with col_dl:
                st.download_button(
                    label="⬇️ Download as .txt",
                    data=full_text.encode("utf-8"),
                    file_name="optimized_resume.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="dl_txt",
                )
            with col_reopt:
                if st.button("🔄 Run Again", use_container_width=True, key="reopt_btn"):
                    st.session_state.pop("optimization_result", None)
                    st.rerun()

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — CHAT WITH RESUME  (ChatGPT-style)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_chat:
        st.markdown("### 💬 Chat with Your Resume")
        st.markdown(
            "<p style='color:#A0A0C0;font-size:0.9rem;'>"
            "Ask anything about your resume — skills, improvements, interview prep, and more. "
            "The AI remembers your full conversation history."
            "</p>", unsafe_allow_html=True,
        )

        # ── Guard: resume must be uploaded first ──
        if "resume_file_bytes" not in st.session_state:
            st.info("📄 Please upload your resume at the top of the page first, then come back here to chat.", icon="⬆️")
            st.stop()

        # ── Step 1: Extract resume text (only once per session) ──
        # We call POST /extract the first time and cache the result.
        # This is much cleaner than loading PDFs inside the frontend.
        if "resume_text_for_chat" not in st.session_state:
            with st.spinner("📄 Reading your resume..."):
                try:
                    resume_text = api_extract(
                        file_bytes = st.session_state["resume_file_bytes"],
                        filename   = st.session_state["resume_filename"],
                    )
                    st.session_state["resume_text_for_chat"] = resume_text
                except Exception as e:
                    st.error(f"❌ Could not read resume: {e}")
                    st.stop()

        resume_text = st.session_state["resume_text_for_chat"]

        # ── Step 2: Initialize chat history ──
        # Stored in session_state so it persists the whole browser session
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        # ── Header row: message count + clear button ──
        col_info, col_clear = st.columns([5, 1])
        with col_info:
            msg_count = len(st.session_state["chat_history"])
            if msg_count > 0:
                st.caption(f"🗨️ {msg_count} message{'s' if msg_count != 1 else ''} in this conversation")
        with col_clear:
            if st.button("🗑️ Clear Chat", key="clear_chat_btn", use_container_width=True):
                st.session_state["chat_history"] = []
                st.rerun()

        # ── Step 3: Show suggested starter questions (only when chat is empty) ──
        if not st.session_state["chat_history"]:
            st.markdown(
                "<div style='text-align:center;padding:2rem 0 1rem;color:#A0A0C0;font-size:1rem;'>"
                "🤖 <b>Hi! I've read your resume.</b> Ask me anything about it.</div>",
                unsafe_allow_html=True,
            )
            st.markdown("**💡 Try asking:**")
            suggestions = [
                "What are my strongest skills?",
                "What skills am I missing for this role?",
                "How can I improve my work experience?",
                "Is my resume ATS-friendly?",
                "Help me rewrite my professional summary.",
                "What keywords should I add?",
            ]
            # Show suggestions as 3-column chip buttons
            cols = st.columns(3)
            for i, suggestion in enumerate(suggestions):
                with cols[i % 3]:
                    if st.button(suggestion, key=f"suggest_{i}", use_container_width=True):
                        # When clicked, store it and rerun so it acts as a sent message
                        st.session_state["chat_prefill"] = suggestion
                        st.rerun()

        # ── Step 4: Display all previous messages (ChatGPT-style) ──
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])

        # ── Step 5: Handle new user input ──
        # Check if a suggestion chip was clicked (sets chat_prefill)
        prefill = st.session_state.pop("chat_prefill", None)
        user_input = st.chat_input("Ask something about your resume...")

        # Use suggestion chip text if no direct input
        if prefill and not user_input:
            user_input = prefill

        if user_input:
            # Add user message to history and show it immediately
            st.session_state["chat_history"].append({"role": "user", "content": user_input})
            with st.chat_message("user", avatar="🧑"):
                st.markdown(user_input)

            # Build the last 6 messages as context for the API (keeps prompts short)
            api_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["chat_history"][:-1][-6:]
            ]

            # Call the FastAPI /chat endpoint and stream the response
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking..."):
                    try:
                        result = api_chat(
                            resume_text = resume_text,
                            message     = user_input,
                            history     = api_history,
                            provider    = provider,
                            api_key     = api_key,
                            top_k       = top_k,
                        )
                        answer = result.get("answer", "Sorry, I didn't get a response. Please try again.")
                    except Exception as e:
                        answer = f"❌ Sorry, something went wrong: {str(e)}"

                st.markdown(answer)

            # Save the AI response to history
            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
