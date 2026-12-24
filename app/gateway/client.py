from langchain_openai import ChatOpenAI

from app.config import settings


def get_langchain_llm() -> ChatOpenAI:
    """Return the app's LangChain client for the local LiteLLM proxy."""
    return ChatOpenAI(
        api_key=settings.LITELLM_API_KEY,
        base_url=settings.LITELLM_BASE_URL,
        model=settings.LITELLM_MODEL,
        temperature=0,
        stream_usage=True,
    )
