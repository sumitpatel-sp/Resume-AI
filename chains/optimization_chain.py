"""
chains/optimization_chain.py — Resume Optimization LangChain LCEL Chain

This chain:
  1. Takes resume text + JD context + user instructions
  2. Sends to LLM with an optimization prompt
  3. Returns the fully rewritten, ATS-optimized resume text
"""

from typing import Dict

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import BaseChatModel


# ─── Prompt Template ───────────────────────────────────────────────────────────

OPTIMIZATION_PROMPT_TEMPLATE = """
You are an expert resume writer and career coach with 15+ years of experience optimizing resumes for ATS systems and human recruiters.

Your task is to rewrite and optimize the candidate's resume to better match the target job description.

## Target Job Description:
{job_description}

## Relevant Job Requirements (from RAG retrieval):
{jd_context}

## Original Resume:
{resume_text}

## User's Optimization Instructions:
{user_instructions}

## Strict Rules:
1. **DO NOT hallucinate or fabricate** experience, skills, dates, companies, or achievements
2. Only enhance what is already there — reframe, clarify, and improve language
3. Use **strong action verbs** (Engineered, Architected, Spearheaded, Optimized, etc.)
4. Incorporate **relevant keywords** from the job description naturally
5. Make bullet points concise, results-oriented, and quantified where possible
6. Ensure the resume is **ATS-friendly** (no tables, no graphics, clean formatting)
7. Maintain the candidate's authentic voice and genuine experience
8. If a section can be improved, improve it. If it's strong, keep it.

## Output Format:
Return the complete, optimized resume as plain text.
Maintain standard resume sections (Summary, Experience, Education, Skills, etc.)
Use clear section headers in ALL CAPS or with proper formatting.
Do NOT include any explanation or commentary — return ONLY the resume text.

Write the optimized resume now:
"""

OPTIMIZATION_PROMPT = PromptTemplate(
    template=OPTIMIZATION_PROMPT_TEMPLATE,
    input_variables=["job_description", "jd_context", "resume_text", "user_instructions"],
)


# ─── Chain Builder ─────────────────────────────────────────────────────────────

def build_optimization_chain(llm: BaseChatModel):
    """
    Build the LCEL optimization chain.

    Chain: PromptTemplate | LLM | StrOutputParser

    Args:
        llm: A LangChain chat model instance (Gemini or OpenAI)

    Returns:
        A callable LCEL chain (RunnableSequence)
    """
    # LCEL chain: prompt → LLM → string parser
    chain = OPTIMIZATION_PROMPT | llm | StrOutputParser()

    def run_optimization(inputs: Dict[str, str]) -> str:
        """Execute the optimization chain and return the rewritten resume."""
        result = chain.invoke(inputs)
        return result.strip()

    return run_optimization
