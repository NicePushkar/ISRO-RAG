import json

from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from langchain_core.runnables import RunnableConfig
import logfire

llm = get_langchain_llm()
_ROUTES = {"conversational", "retrieval", "out_of_scope"}


def _parse_decision(content: str) -> tuple[str, str]:
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return "undecided", ""

    if (
        not isinstance(result, dict)
        or set(result) != {"route", "query"}
        or not isinstance(result["route"], str)
        or result["route"] not in _ROUTES
        or not isinstance(result["query"], str)
    ):
        return "undecided", ""

    route, query = result["route"], result["query"].strip()
    if (route == "retrieval") != bool(query):
        return "undecided", ""
    return route, query


def planner_node(state: AgentState, config: RunnableConfig):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Choose one route:
    - conversational: greetings or requests answerable from conversation history alone, including requests to summarize or recap the conversation and follow-ups about an earlier answer.
    - retrieval: questions about ISRO and Department of Space annual reports (missions, satellites, launch vehicles, space applications), Indian Space Policy 2023 (ISRO, IN-SPACe, NSIL, Department of Space), or Government of India financial/procurement rules (GFR 2017 and Manual for Procurement of Goods). Do not mark these out of scope just because the exact answer may be absent. Resolve follow-up references and preserve names, years, and rule numbers in the standalone search query.
    - out_of_scope: requests unrelated to both the conversation and those collection topics.

    Examples:
    History: assistant explained Chandrayaan-3. Latest: "What about its launch date?" -> retrieval, query "Chandrayaan-3 launch date".
    History: assistant just explained a procurement rule. Latest: "Can you explain that more simply?" -> conversational.
    History: user and assistant discussed several topics. Latest: "Summarize our conversation so far." -> conversational.
    Latest: "Who won the cricket match?" -> out_of_scope.

    Return only a JSON object with exactly these string fields: route and query.
    For conversational or out_of_scope, query must be empty. For retrieval, query must be non-empty.
    Example: {{"route":"retrieval","query":"GFR 2017 procurement rule 149"}}
    """
    with logfire.span("Planner Decision"):
        result = llm.invoke(prompt, config=config).content
        route, query = _parse_decision(result)
        logfire.info(f"Planner route: {route}")

    if route == "conversational":
        return {
            "route": route,
            "current_query": "",
            "documents": [],
            "retrieval_candidates": [],
            "selected_chunks": [],
            "generation_metadata": {},
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    if route == "out_of_scope":
        return {
            "route": route,
            "current_query": "",
            "documents": [],
            "retrieval_candidates": [],
            "selected_chunks": [],
            "generation_metadata": {},
            "status": "Request is outside the supported topics.",
            "plan": ["Intent: Out of scope", "Retrieval: Skipped"],
        }

    if route == "undecided":
        return {
            "route": route,
            "current_query": "",
            "documents": [],
            "retrieval_candidates": [],
            "selected_chunks": [],
            "generation_metadata": {},
            "status": "Could not determine how to handle the request.",
            "plan": ["Intent: Unclear", "Retrieval: Skipped"],
        }

    return {
        "route": route,
        "current_query": query,
        "documents": [],
        "retrieval_candidates": [],
        "selected_chunks": [],
        "generation_metadata": {},
        "status": f"Technical research needed. Searching for: {query}",
        "plan": ["Intent: Technical", f"Search Term: {query}"],
    }
