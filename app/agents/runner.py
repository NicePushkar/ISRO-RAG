import logfire
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

from app.config import settings
from app.agents.graph import rag_agent

logfire.configure(
    service_name="enterprise-rag-agent",
    send_to_logfire=True,
)


def run_question(question: str, thread_id: str = "local-rag-test"):
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        raise RuntimeError("Set the full Langfuse project keys in .env before running.")

    Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        base_url=settings.LANGFUSE_BASE_URL,
    )
    try:
        return rag_agent.invoke(
            {
                "messages": [{"role": "user", "content": question}],
                "route": "",
                "current_query": "",
                "documents": [],
                "retrieval_candidates": [],
                "selected_chunks": [],
                "generation_metadata": {},
                "plan": [],
                "status": "",
                "final_answer": "",
            },
            config={
                "configurable": {"thread_id": thread_id},
                "callbacks": [CallbackHandler()],
                "metadata": {"langfuse_session_id": thread_id},
                "run_name": "isro-rag-question",
            },
        )
    finally:
        get_client().flush()
