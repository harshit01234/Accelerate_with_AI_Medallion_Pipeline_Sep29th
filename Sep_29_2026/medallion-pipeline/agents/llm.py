"""Return a LangChain chat model for the active LLM provider."""

from core.config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL,
    GEMINI_MODEL, GITHUB_BASE_URL, GITHUB_MODEL, GITHUB_TOKEN,
    GOOGLE_API_KEY, GROQ_API_KEY, GROQ_MODEL,
    LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL,
)


_PROVIDER_KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY),
    "groq": ("GROQ_API_KEY", GROQ_API_KEY),
    "openai": ("OPENAI_API_KEY", OPENAI_API_KEY),
    "github": ("GITHUB_TOKEN", GITHUB_TOKEN),
    "gemini": ("GOOGLE_API_KEY", GOOGLE_API_KEY),
}


def get_llm(temperature: float = 0.0):
    """Instantiate and return a LangChain chat model for the configured provider."""
    key_name, key_value = _PROVIDER_KEYS.get(LLM_PROVIDER, (None, None))
    if key_name and not key_value.strip():
        raise ValueError(
            f"{key_name} is empty in medallion-pipeline/.env (LLM_PROVIDER={LLM_PROVIDER}). "
            "Add the key and restart Streamlit."
        )
    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            api_key=ANTHROPIC_API_KEY, model=ANTHROPIC_MODEL, temperature=temperature
        )
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        options = {"reasoning_format": "hidden"} if GROQ_MODEL.startswith("openai/gpt-oss-") else {}
        return ChatGroq(
            api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=temperature, **options
        )
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key=OPENAI_API_KEY, model=OPENAI_MODEL, temperature=temperature
        )
    if LLM_PROVIDER == "github":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key=GITHUB_TOKEN, model=GITHUB_MODEL,
            base_url=GITHUB_BASE_URL, temperature=temperature,
        )
    if LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            api_key=GOOGLE_API_KEY, model=GEMINI_MODEL, temperature=temperature
        )
    raise ValueError(
        f"Unknown or unconfigured LLM_PROVIDER: {LLM_PROVIDER!r}. "
        "Add ANTHROPIC_API_KEY, GROQ_API_KEY, or another provider key to .env."
    )
