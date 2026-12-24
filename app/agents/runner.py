import logfire

from app.config import settings
from app.agents.graph import rag_agent
from app.observability import flush_langfuse, langfuse_handler

logfire.configure(
    token=settings.LOGFIRE_TOKEN,
    service_name="enterprise-rag-agent",
    send_to_logfire=True,
)


def run_question(question: str, thread_id: str = "local-rag-test"):
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        raise RuntimeError("Set the full Langfuse project keys in .env before running.")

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
                "callbacks": [langfuse_handler()],
                "metadata": {
                    "langfuse_session_id": thread_id,
                    "ls_model_name": settings.LITELLM_MODEL,
                },
                "run_name": "isro-rag-question",
            },
        )
    finally:
        flush_langfuse()
