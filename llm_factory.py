"""
llm_factory.py — AI Model Builder
===================================

WHAT IS THIS FILE?
  This file has ONE job: given a provider name and an API key,
  it returns a "LLM object" — an AI model we can talk to.

WHY IS IT A SEPARATE FILE?
  We support 3 different AI providers: Gemini, OpenAI, and HuggingFace.
  Instead of putting provider-specific code inside main.py (which would get messy),
  we put it all here. main.py just calls get_llm() and gets back a usable AI model.
  This is called the "Factory Pattern" — one function that builds different things
  depending on what you ask for.

HOW IS THE LLM OBJECT USED?
  Once we have the llm object, we pass it to our prompt chains:
    chain = PROMPT | llm | output_parser
  The chain sends the prompt → llm answers → parser extracts the text.
"""

from config import (
    GEMINI_MODEL, OPENAI_MODEL, HUGGINGFACE_MODEL,
    TEMPERATURE, MAX_OUTPUT_TOKENS,
)


def get_llm(provider: str, api_key: str):
    """
    Build and return an AI model object for the given provider.

    Args:
        provider: which AI service to use — "gemini", "openai", or "huggingface"
        api_key:  the API key for that service

    Returns:
        A LangChain chat model that we can use in our prompt chains.

    Example:
        llm = get_llm("gemini", "AIzaSy...")
        chain = prompt | llm | StrOutputParser()
    """

    if provider == "gemini":
        # Google's Gemini model — free tier available, fast and capable
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=api_key,
            temperature=TEMPERATURE,           # 0.3 = focused, not too random
            max_output_tokens=MAX_OUTPUT_TOKENS,  # cap the response length
        )

    elif provider == "openai":
        # OpenAI's GPT model — industry standard, requires paid API
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=api_key,
            temperature=TEMPERATURE,
            max_tokens=MAX_OUTPUT_TOKENS,
        )

    elif provider == "huggingface":
        # HuggingFace Inference API — free tier available, open-source models
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        # HuggingFace needs two objects: an Endpoint (handles the API call)
        # and a ChatHuggingFace wrapper (makes it compatible with LangChain)
        endpoint = HuggingFaceEndpoint(
            repo_id=HUGGINGFACE_MODEL,
            huggingfacehub_api_token=api_key,
            temperature=TEMPERATURE,
            max_new_tokens=MAX_OUTPUT_TOKENS,
        )
        return ChatHuggingFace(llm=endpoint)

    else:
        # If someone passes an unknown provider name, give a clear error
        raise ValueError(
            f"Unknown AI provider: '{provider}'. "
            "Please choose one of: gemini, openai, huggingface"
        )
