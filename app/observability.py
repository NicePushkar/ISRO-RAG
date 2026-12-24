from functools import lru_cache

from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

from app.config import settings


@lru_cache(maxsize=1)
def langfuse_handler():
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return None
    Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        base_url=settings.LANGFUSE_BASE_URL,
    )
    return CallbackHandler()


def flush_langfuse():
    if settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY:
        get_client().flush()
