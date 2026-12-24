import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings:
    LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_URL") or os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"

    # --- LOCAL LLM GATEWAY ---
    LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
    LITELLM_API_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-local-dev")
    LITELLM_MODEL = os.getenv("LITELLM_MODEL", "isro-rag")

    # --- LOCAL OBSERVABILITY ---
    LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
    LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
    LANGFUSE_BASE_URL = os.getenv(
        "LANGFUSE_BASE_URL", os.getenv("LANGFUSE_HOST", "http://localhost:3000")
    )

settings = Settings()
