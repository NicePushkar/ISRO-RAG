from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict):
    # Using Annotated with operator.add ensures that messages
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    route: str  # conversational, retrieval, out_of_scope, or undecided
    current_query: str  # standalone retrieval query, empty for other routes
    documents: List[str]  # fetched documents
    retrieval_candidates: List[dict]  # Qdrant results before reranking
    selected_chunks: List[dict]  # reranked candidates retained for the answer
    generation_metadata: dict  # timing and provider-returned usage metadata
    plan: List[str]  # execution plan
    status: str  # agent status
    final_answer: str  # final answer
