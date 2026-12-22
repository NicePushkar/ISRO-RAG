from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from langchain_core.runnables import RunnableConfig
import logfire

llm = get_langchain_llm()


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
    
    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If the latest message needs information from the document collection, output a refined, standalone search query. The collection covers ISRO and Department of Space annual reports (missions, satellites, launch vehicles, and space applications), Indian Space Policy 2023 (roles of ISRO, IN-SPACe, NSIL, and the Department of Space), and Government of India financial and procurement rules (General Financial Rules 2017 and the Manual for Procurement of Goods). Use the conversation to resolve references and include relevant mission names, years, or rule numbers when known.
    
    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    # alternate second prompt for more technical queries:  If it is a question about ISRO missions, Indian Space Policy, or government financial and procurement rules that requires information from the PDFs, output a refined search query.

    with logfire.span("Planner Decision"):
        decision = llm.invoke(prompt, config=config).content.strip()
        logfire.info(f"Intent identified: {decision}")

    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
