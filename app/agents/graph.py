from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node

# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)
workflow.add_node("conversation_response", generate_node)
workflow.add_node("out_of_scope_response", generate_node)
workflow.add_node("planner_fallback", generate_node)


# 3. Define the Edges & Routing Logic
def route_planner(state: AgentState):
    """
    Return the validated planner route so the graph diagram shows each outcome.
    """
    route = state["route"]
    if route in {"retrieval", "conversational", "out_of_scope", "undecided"}:
        return route
    return "undecided"


workflow.set_entry_point("planner")


# Planner routes each validated intent to its matching path.
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retrieval": "retriever",
        "conversational": "conversation_response",
        "out_of_scope": "out_of_scope_response",
        "undecided": "planner_fallback",
    },
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)
workflow.add_edge("conversation_response", END)
workflow.add_edge("out_of_scope_response", END)
workflow.add_edge("planner_fallback", END)


# --- MEMORY UPGRADE ---
# MemorySaver allows the agent to remember conversations based on 'thread_id'
checkpointer = MemorySaver()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)
