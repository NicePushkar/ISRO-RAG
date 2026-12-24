import logfire
import os
from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), service_name="enterprise-rag-api", send_to_logfire=True)

# Now safe to import app modules - logfire is already active
import json

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from app.agents.graph import rag_agent
from app.config import settings
from app.services.embeddings import EMBEDDING_MODEL_ID
from app.observability import flush_langfuse, langfuse_handler

from pydantic import BaseModel
from typing import Optional


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API for ISRO")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


def response_payload(question, thread_id, final_output, execution_nodes):
    route = final_output.get("route", "undecided")
    retrieval_candidates = final_output.get("retrieval_candidates", [])
    selected_chunks = final_output.get("selected_chunks", [])
    retrieval_metadata = None
    if route == "retrieval":
        retrieval_metadata = {
            "query": final_output.get("current_query", ""),
            "strategy": "Dense Qdrant search followed by FlashRank reranking",
            "candidate_count": len(retrieval_candidates),
            "selected_count": len(selected_chunks),
        }

    return {
        "question": question,
        "thread_id": thread_id,
        "answer": final_output.get("final_answer"),
        "thought_process": final_output.get("plan"),
        "status": final_output.get("status"),
        "sources": final_output.get("documents", []),
        "execution_route": route,
        "execution_nodes": execution_nodes,
        "retrieval_metadata": retrieval_metadata,
        "retrieved_chunks": retrieval_candidates,
        "selected_chunks": selected_chunks,
        "model_metadata": {
            "llm_alias": settings.LITELLM_MODEL,
            "embedding_model": EMBEDDING_MODEL_ID if route == "retrieval" else None,
            **(final_output.get("generation_metadata") or {}),
        },
    }


def sse_event(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
    
    
@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}
    
    
@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "route": "",
        "current_query": q,
        "documents": [],
        "retrieval_candidates": [],
        "selected_chunks": [],
        "generation_metadata": {},
        "plan": ["Start"],
        "status": "Initializing Graph...",
        "final_answer": "",
    }
    
    # Configuration for Memory (Thread ID)
    handler = langfuse_handler()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [handler] if handler else [],
        "metadata": {"langfuse_session_id": thread_id, "ls_model_name": settings.LITELLM_MODEL},
        "run_name": "isro-rag-question",
    }
    
    execution_nodes = []
    route = "undecided"
    try:
        for update in rag_agent.stream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_update in update.items():
                execution_nodes.append(node_name)
                if node_name == "planner":
                    route = node_update.get("route", route)

        final_output = rag_agent.get_state(config).values
        return response_payload(q, thread_id, final_output, execution_nodes)
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": [],
            "thread_id": thread_id,
            "execution_route": route,
            "execution_nodes": execution_nodes,
            "retrieval_metadata": None,
            "retrieved_chunks": [],
            "selected_chunks": [],
            "model_metadata": {"llm_alias": settings.LITELLM_MODEL},
            "error": "The RAG request failed. Check the backend logs and try again.",
        }
    finally:
        flush_langfuse()


@app.post("/query/stream")
def query_stream(request: QueryRequest):
    """Stream native LLM chunks and graph metadata as Server-Sent Events."""
    initial_state = {
        "messages": [{"role": "user", "content": request.q}],
        "route": "",
        "current_query": request.q,
        "documents": [],
        "retrieval_candidates": [],
        "selected_chunks": [],
        "generation_metadata": {},
        "plan": ["Start"],
        "status": "Initializing Graph...",
        "final_answer": "",
    }
    handler = langfuse_handler()
    config = {
        "configurable": {"thread_id": request.thread_id},
        "callbacks": [handler] if handler else [],
        "metadata": {"langfuse_session_id": request.thread_id, "ls_model_name": settings.LITELLM_MODEL},
        "run_name": "isro-rag-question",
    }

    def events():
        execution_nodes = []
        route = "undecided"
        retrieval_query = request.q
        try:
            stream = rag_agent.stream(
                initial_state,
                config=config,
                stream_mode=["updates", "messages"],
            )
            for mode, data in stream:
                if mode == "updates":
                    for node_name, node_update in data.items():
                        execution_nodes.append(node_name)
                        if node_name == "planner":
                            route = node_update.get("route", route)
                            retrieval_query = node_update.get("current_query", retrieval_query)
                            yield sse_event("route", {"route": route})
                        yield sse_event("execution", {"node": node_name})
                        if node_name == "retriever":
                            candidates = node_update.get("retrieval_candidates", [])
                            selected = node_update.get("selected_chunks", [])
                            yield sse_event("retrieval", {
                                "query": retrieval_query,
                                "strategy": "Dense Qdrant search followed by FlashRank reranking",
                                "candidate_count": len(candidates),
                                "selected_count": len(selected),
                                "retrieved_chunks": candidates,
                                "selected_chunks": selected,
                            })
                elif mode == "messages":
                    chunk, metadata = data
                    if metadata.get("langgraph_node") not in {
                        "responder", "conversation_response"
                    }:
                        continue
                    if isinstance(chunk.content, str) and chunk.content:
                        yield sse_event("answer_chunk", {"text": chunk.content})
                    elif isinstance(chunk.content, list):
                        for part in chunk.content:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                yield sse_event("answer_chunk", {"text": part["text"]})

            final_output = rag_agent.get_state(config).values
            payload = response_payload(request.q, request.thread_id, final_output, execution_nodes)
            payload.pop("retrieved_chunks", None)
            payload.pop("selected_chunks", None)
            yield sse_event("complete", payload)
        except Exception as e:
            logfire.error(f"Backend streaming failed: {e}")
            yield sse_event("error", {
                "message": "The response stream failed. Check the backend logs and retry.",
                "partial": bool(execution_nodes),
            })
        finally:
            flush_langfuse()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
