from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict):
    # Using Annotated with operator.add ensures that messages
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    current_query: str  # user query
    documents: List[str]  # fetched documents
    plan: List[str]  # execution plan
    status: str  # agent status
    final_answer: str  # final answer
