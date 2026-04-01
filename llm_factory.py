"""
llm_factory.py — Shared LLM factory for Streamlit & FastAPI

Supports: Gemini | OpenAI | HuggingFace Inference API
"""

from config import (
    GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL,
    TEMPERATURE, MAX_OUTPUT_TOKENS,
)


def get_llm(provider: str, api_key: str):
    """
    Build and return a LangChain chat model instance.

    Args:
        provider: "gemini" | "openai" | "huggingface"
        api_key:  API key for the chosen provider

    Returns:
        A LangChain BaseChatModel instance
    """
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=api_key,
            temperature=TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=api_key,
            temperature=TEMPERATURE,
            max_tokens=MAX_OUTPUT_TOKENS,
        )

    elif provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        endpoint = HuggingFaceEndpoint(
            repo_id=HUGGINGFACE_MODEL,
            huggingfacehub_api_token=api_key,
            temperature=TEMPERATURE,
            max_new_tokens=MAX_OUTPUT_TOKENS,
        )
        return ChatHuggingFace(llm=endpoint)

    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            "Choose from: gemini, openai, huggingface"
        )
