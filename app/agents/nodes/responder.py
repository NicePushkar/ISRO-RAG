from time import perf_counter

import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from langchain_core.runnables import RunnableConfig


llm = get_langchain_llm()


def generate_node(state: AgentState, config: RunnableConfig):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Uses the shared LangChain client configured for the local LiteLLM proxy.
    """
    route = state["route"]

    if route == "out_of_scope":
        content = (
            "I can help with ISRO and Department of Space reports, Indian Space "
            "Policy 2023, and Government of India financial and procurement rules."
        )
        return {
            "final_answer": content,
            "status": "Request declined as out of scope.",
            "plan": state["plan"],
            "generation_metadata": {},
            "messages": [{"role": "assistant", "content": content}],
        }

    if route == "undecided":
        content = "I couldn't determine how to handle that request. Please rephrase it."
        return {
            "final_answer": content,
            "status": "Planner result was invalid; retrieval skipped.",
            "plan": state["plan"],
            "generation_metadata": {},
            "messages": [{"role": "assistant", "content": content}],
        }

    history_str = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    if route == "conversational":
        logfire.info("Generating conversational response using memory.")
        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """
    else:
        logfire.info("Generating technical RAG response.")
        max_context_chars = 25000
        full_context = ""

        for doc in state["documents"]:
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated to fit Groq TPM limits.")
                break

        prompt = f"""
        You are a Senior Technical Architect.
        Answer the question using the TECHNICAL CONTEXT provided.

        TECHNICAL CONTEXT:
        {full_context}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        "{user_msg}"
        """

    with logfire.span("✍️ LLM Synthesis"):
        try:
            started = perf_counter()
            response = None
            content_parts = []
            for chunk in llm.stream(prompt, temperature=0.1, config=config):
                response = chunk
                if isinstance(chunk.content, str):
                    content_parts.append(chunk.content)
                elif isinstance(chunk.content, list):
                    content_parts.extend(
                        part["text"]
                        for part in chunk.content
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    )
            generation_metadata = {"duration_ms": round((perf_counter() - started) * 1000, 1)}
            if response and response.usage_metadata:
                generation_metadata["token_usage"] = response.usage_metadata
            provider_model = (response.response_metadata or {}).get("model_name") if response else None
            if provider_model:
                generation_metadata["provider_model"] = provider_model
            content = "".join(content_parts)
            logfire.info("Response synthesised via LiteLLM.")

            return {
                "final_answer": content,
                "status": "Response generated.",
                "plan": state["plan"],
                "generation_metadata": generation_metadata,
                "messages": [{"role": "assistant", "content": content}],
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")
            raise e
