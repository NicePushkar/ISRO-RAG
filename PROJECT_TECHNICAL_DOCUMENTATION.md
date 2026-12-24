# ISRO RAG Project Technical Documentation

> Evidence policy: this document describes the checked-in implementation and configuration. It does not treat comments, installed packages, or planning notes as proof that a feature works. Runtime facts are marked separately from source-code facts. No `.env` values or credentials are included.

## Table of contents

1. [Project overview](#1-project-overview)
2. [Repository and entry points](#2-repository-and-entry-points)
3. [Architecture and execution flow](#3-architecture-and-execution-flow)
4. [Data acquisition and parsing](#4-data-acquisition-and-parsing)
5. [Chunking](#5-chunking)
6. [Embeddings](#6-embeddings)
7. [Vector database and storage](#7-vector-database-and-storage)
8. [Query processing and retrieval](#8-query-processing-and-retrieval)
9. [LLM and response generation](#9-llm-and-response-generation)
10. [LangChain and LangGraph](#10-langchain-and-langgraph)
11. [Guardrails and evaluation](#11-guardrails-and-evaluation)
12. [Observability](#12-observability)
13. [Configuration and dependencies](#13-configuration-and-dependencies)
14. [Infrastructure](#14-infrastructure)
15. [Execution walkthroughs](#15-execution-walkthroughs)
16. [Implementation status and unknowns](#16-implementation-status-and-unknowns)
17. [Revision history](#17-revision-history)

## 1. Project overview

### Objective

There is no README or formal project objective in the repository. From the implemented flow and the planner prompt, this is a document question-answering application intended to search a collection described in code as ISRO and Department of Space annual reports, Indian Space Policy 2023, and Government of India financial and procurement rules. The application ingests supported local files, stores embedded chunks in Qdrant, and answers questions through a LangGraph workflow.

### Implemented components

- Local file ingestion and parsing in `app/ingestion/`.
- Markdown-aware token-based chunking in `app/ingestion/chunking/chonkie_chunking.py`.
- Local `SentenceTransformer` embeddings using `BAAI/bge-base-en-v1.5`.
- Qdrant collection creation/upsert and dense vector search.
- FlashRank reranking.
- A LangGraph planner → optional retriever → responder graph.
- A FastAPI application exposing `/`, `/graph`, `/query`, and `/query/stream`.
- A static HTML/CSS/JavaScript Q&A frontend in `frontend/`, configured to stream from the FastAPI `/query/stream` endpoint.
- A LangChain `ChatOpenAI` client pointed at a local LiteLLM OpenAI-compatible endpoint. LiteLLM is configured to call Groq model endpoints.
- Logfire calls in ingestion and agent/retrieval code, plus a Langfuse callback in the CLI runner.

The application is not entirely local: the LiteLLM config routes generation to Groq. Embedding inference is configured to run locally. Qdrant endpoint location is supplied through environment configuration and is not determined by the code alone.

## 2. Repository and entry points

| Path | Role verified from source |
|---|---|
| `app/ingestion/processor.py` | CLI-capable ingestion orchestration; parses, chunks, embeds, creates a collection if absent, and upserts points. |
| `app/ingestion/loaders/` | Local-file parsers for PDF, HTML, text, and Office documents. |
| `app/ingestion/chunking/chonkie_chunking.py` | Markdown-aware recursive chunking implementation. |
| `app/services/embeddings/embedding.py` | Local model loading and document/query embedding functions. |
| `app/services/retrieval/qdrant_service.py` | Query embedding and Qdrant dense search. |
| `app/services/retrieval/reranking_service.py` | FlashRank reranker. |
| `app/agents/graph.py` | LangGraph state graph, four-way planner routing, in-memory checkpointer; its topology backs `/graph`. |
| `app/agents/runner.py` | `run_question()` command-line-oriented graph invocation with Langfuse and Logfire setup. |
| `app/main.py` | FastAPI app; `/query` invokes the graph and `/graph` renders its topology. |
| `frontend/` | Static Q&A interface; `js/config.js` sets the API base URL and `js/script.js` streams `/query/stream`, renders answers, and displays returned execution and retrieval details. |
| `app/gateway/client.py` | LangChain OpenAI-compatible client for LiteLLM. |
| `infra/docker-compose.yml` | LiteLLM service definition. |
| `infra/litellm/config.yaml` | LiteLLM model aliases, Groq routes, retry and fallback settings. |
| `infra/langfuse/docker-compose.yml` | Langfuse and its configured dependencies. |
| `Commands.md` | PowerShell commands for starting existing Qdrant and the LiteLLM/Langfuse Compose projects, plus a sample question command. |

`run_question()`, the FastAPI app in `app/main.py`, and the `if __name__ == "__main__"` block in `processor.py` are application entry points. No automated test files were found in the inspected repository file list.

The root `Notes` file contains ideas and references to Portkey, LangSmith, guardrails, parent-child retrieval, and other future or historical items. Those notes do not match the current code in several places and are not implementation evidence.

## 3. Architecture and execution flow

### Verified query path

```mermaid
flowchart TD
    Q[POST /query or run_question] --> P[planner_node: validated route and query]
    P -->|retrieval| V[retrieve_node]
    P -->|conversational| C[conversation_response]
    P -->|out_of_scope| O[out_of_scope_response]
    P -->|invalid result| U[planner_fallback]
    V --> E[embed_query]
    E --> D[Qdrant dense query_points: limit 15]
    D --> F[FlashRank rerank: retain up to 5]
    F --> R[responder: answer from retrieved context]
    R --> L[ChatOpenAI via LiteLLM]
    C --> L
    L --> A[final_answer and assistant message]
    O --> A[fixed out-of-scope reply]
    U --> A[fixed rephrase reply]
```

The graph is compiled with `MemorySaver`. It stores messages in process memory, keyed by `thread_id`; it is not a persistent database-backed conversation store. `run_question()` defaults to `local-rag-test`. FastAPI `/query` defaults to `default_user`, so requests with no ID share that thread until the server restarts. The API response includes the active thread ID. Restarting the process clears these conversations.

### Verified ingestion path

```mermaid
flowchart TD
    CLI["python -m app.ingestion.processor path [source_type] [--wipe]"] --> DIR[run_universal_ingestion]
    DIR --> FILE[process_directory / process_file]
    FILE --> PARSE[Parser selected by file extension]
    PARSE --> CHUNK[chunk_text]
    CHUNK --> EMBED[embed_texts]
    EMBED --> COL{enterprise_rag collection exists?}
    COL -->|No| CREATE[Create collection with model-reported dimension and cosine distance]
    COL -->|Yes| UPSERT[Upsert each chunk vector with text and source metadata payload]
    CREATE --> UPSERT
```

The actual data path stores extracted text and vectors in Qdrant; the code does not write parsed text or chunk files to a separate output directory.

## 4. Data acquisition and parsing

### Acquisition and local inputs

No crawler, downloader, or scraping flow is implemented in the inspected application source. The parsers read local paths. Although Scrapy, Playwright, and related packages appear in `requirements.txt`, their presence does not establish a working acquisition pipeline.

The repository currently contains these files under `data/raw/pdfs/`:

- `annual-report-2022-23-eng.pdf`
- `annual-report-2023-24-english.pdf`
- `annual-report-2024-25-eng.pdf`
- `annual-report-2025-26-eng-29042026-rev.pdf`
- `GFR2017_06082021.pdf`
- `indianspacepolicy2023.pdf`
- `manual-for-procurement-of-goods.pdf`

Their presence does not verify that they were successfully parsed or are currently present in the configured Qdrant collection.

### Supported processor formats

`process_file()` in `app/ingestion/processor.py` selects parsers for `.pdf`, `.html`/`.htm`, `.txt`, `.docx`, and `.pptx`. Other extensions are logged as unsupported and skipped.

| Format | Implementation | Verified behavior and limits |
|---|---|---|
| PDF | `app/ingestion/loaders/pdf.py:parse_pdf` | Uses a module-level Docling `DocumentConverter`, exports `result.document` as Markdown, returns the resulting string. No explicit OCR configuration or page metadata transfer is present in this path. |
| HTML | `app/ingestion/loaders/html.py:parse_html` | Reads a local UTF-8 file, removes script/style/meta/noscript elements with BeautifulSoup, and returns cleaned text. It does not fetch remote URLs. |
| Text | `app/ingestion/loaders/text.py:parse_text` | Reads a local UTF-8 file with decoding errors ignored. |
| DOCX/PPTX | `app/ingestion/loaders/office.py:parse_office` | Uses `unstructured.partition.auto.partition` and joins returned elements as text. |
| Fallback PDF | `app/ingestion/loaders/fallback_pdf.py:parse_pdf` | Defines a separate pypdf/pdfplumber parser, but `process_file()` imports and calls the Docling parser instead. This fallback path is not connected to the current ingestion route. `pypdf` is not listed in `requirements.txt`. |

The processor calls `chunk_text(full_text)` after parsing. Any source page boundaries emitted by a parser are not passed as metadata into chunking or the Qdrant payload in this implementation.

## 5. Chunking

`chunk_text()` in `app/ingestion/chunking/chonkie_chunking.py` implements Markdown-aware recursive chunking using the tokenizer associated with `BAAI/bge-base-en-v1.5`.

| Setting | Verified value/behavior | Evidence |
|---|---|---|
| Parent chunk budget | 1536 tokens | `_PARENT_SIZE`; passed to the parent `RecursiveChunker`. |
| Child chunk budget | 384 tokens nominally, with special-token, overlap, heading, and safety budgets subtracted during splitting/rendering | `_CHILD_SIZE`, `_resources()`, `chunk_text()`. |
| Overlap | 32 tokens | `_OVERLAP`; `tail()` and child body budget. |
| Minimum child size | 64 tokens | `_MIN_CHILD_SIZE`; used while joining/splitting bodies. |
| Heading budget | Up to 32 tokens | `_HEADING_BUDGET`; reduced to the maximum heading token count when smaller. |
| `chunk_size` argument | Default is 1500, but the implementation documents it as backward-compatible and does not use it to set the fixed parent/child budgets. | `chunk_text(text, chunk_size=1500)`. |
| Split rules | Markdown blocks, blank lines, lines, sentence-like delimiters, then whitespace through Chonkie recursive rules. | `_resources()` and `_split_blocks()`. |
| Structure preservation | Markdown headings and table headers may be prefixed into child chunks; a custom rule recognizes `$$...$$` and `\[...\]` display math blocks. | `_markdown_boundaries()`, `_math_block()`, `render()`. |
| Output | Ordered `list[str]` of child text chunks. | `chunk_text()`. |

Parent chunks are temporary in the chunking algorithm. The processor stores each returned child chunk separately. No explicit parent identifier, parent text, or child-to-parent relation is written to Qdrant. Calling this “parent-child retrieval” would therefore overstate the persisted retrieval implementation.

## 6. Embeddings

`app/services/embeddings/embedding.py` uses `SentenceTransformer` with `EMBEDDING_MODEL_ID = "BAAI/bge-base-en-v1.5"` from `app/services/embeddings/__init__.py`.

- The model is loaded lazily and protected by a `threading.Lock`.
- Loading first requests `local_files_only=True`, then retries without that option after `LocalEntryNotFoundError` or `OSError`. The second call can retrieve model assets if they are unavailable locally; no explicit network-disable policy is present.
- `embed_texts()` encodes batches of 32 with `normalize_embeddings=True`, `convert_to_numpy=True`, and no progress bar. It returns Python lists via `.tolist()`.
- `embed_query()` prepends `Represent this sentence for searching relevant passages: `, then calls `embed_texts()` for the single query.
- Ingestion calls `embed_texts()` on document chunks without that query prefix.
- `get_embedding_dim()` asks the loaded model for its dimension. Collection creation uses this dynamic value. No literal embedding dimension is configured in source, and the actual dimension of the current external Qdrant collection was not inspected.
- `GEMINI_API_KEY`, `google-generativeai`, and `langchain-google-genai` are not used by this embedding implementation.

## 7. Vector database and storage

### Collection and writes

The collection name is hard-coded as `enterprise_rag` in `app/config.py`. If missing, `run_universal_ingestion()` creates it using the embedding model's reported dimension and `models.Distance.COSINE`. If it already exists, this code does not validate its vector configuration against the current model.

For each chunk, `process_file()` creates a deterministic UUIDv5 document ID from the normalized real file path, then a deterministic UUIDv5 point ID from the document ID and chunk index. It upserts with `wait=True`.

The payload fields explicitly written are:

| Field | Value |
|---|---|
| `text` | Chunk text |
| `source` | Input filename |
| `source_type` | Directory-derived or caller-provided source type |
| `document_id` | UUIDv5 derived from normalized real file path |
| `chunk_index` | Zero-based enumeration index |

No page number, heading path, original file path, parser version, or parent chunk is added by this code.

### Endpoint and persistence

Query retrieval constructs `QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)`. The ingestion processor instead constructs `QdrantClient(url=os.getenv("QDRANT_URL"))`, so it does not pass `QDRANT_API_KEY` and does not use the `QDRANT_CLUSTER_ENDPOINT` fallback from settings. The current `.env.example` does not declare the Qdrant variables. This is a configuration mismatch to account for when verifying ingestion against an authenticated or cluster endpoint.

There is no Qdrant service in the checked-in Compose files. `Commands.md` attempts to start an existing container using the `qdrant/qdrant` image, but the actual Qdrant container definition, bind mount, volume, and data location are not in this repository. Qdrant persistence and currently stored collection contents are therefore **NOT OPERATIONALLY VERIFIED** from repository configuration.

The optional `wipe=True` path deletes the `enterprise_rag` collection before recreating it. Running ingestion with `--wipe` is destructive to that collection's current contents.

## 8. Query processing and retrieval

### Planner and routing

`planner_node()` sends conversation history and the latest message to the LLM. It requests a JSON object with `route` and `query`, where route is `conversational`, `retrieval`, or `out_of_scope`. Retrieval queries must be nonempty; other routes require an empty query. The prompt includes examples for contextual follow-ups, conversation summaries, and unrelated questions.

`_parse_decision()` validates the JSON shape, field types, route, and query/route combination. Invalid output becomes `undecided`, which skips retrieval and returns a fixed request-to-rephrase message. The LLM classification itself remains probabilistic; schema validation does not verify that the chosen route is correct. `route_planner()` sends retrieval to `retrieve_node()` and sends the other three routes to their response paths.

### Dense retrieval and reranking

`search_enterprise_knowledge()` embeds a query and calls Qdrant `query_points()` with `with_payload=True`. It applies no payload filter, keyword search, sparse search, hybrid fusion, or score threshold. The function's default `limit` is 8, but `retrieve_node()` explicitly requests 15.

The Qdrant service returns a list of dictionaries with `content`, `source`, and `score`. The retriever passes only `content` strings to FlashRank and then converts the top five reranked strings to `CONTENT: ...` strings for response generation. The raw Qdrant result dictionaries are also returned in `retrieval_candidates` for CLI diagnostics; source and Qdrant scores are not included in the responder's selected-document strings. The agent state stores `documents: List[str]` and `retrieval_candidates: List[dict]`.

`rerank_documents()` calls `flashrank.Ranker()` without an explicit model name and retains up to five results. The source comment names `ms-marco-MiniLM-L-6-v2`, while another comment calls the model TinyBERT; the constructor itself does not specify the model. Therefore the exact runtime reranker model is **NOT FOUND** in explicit application configuration. Reranker scores are logged for the top candidate but are not returned or used to gate generation. On reranking exceptions, it returns the first `top_n` input documents.

If Qdrant query/embedding raises, `search_enterprise_knowledge()` logs the error and returns an empty list. The graph then continues to the responder with an empty context; the retrieval error is not raised to the caller by this function.

## 9. LLM and response generation

`get_langchain_llm()` in `app/gateway/client.py` constructs `langchain_openai.ChatOpenAI` using:

- `base_url`: `LITELLM_BASE_URL`, default `http://localhost:4000/v1`.
- `api_key`: `LITELLM_MASTER_KEY`, with an application fallback of `sk-local-dev`.
- `model`: `LITELLM_MODEL`, default `isro-rag`.
- Constructor `temperature`: 0.

`infra/litellm/config.yaml` maps `isro-rag` to `groq/openai/gpt-oss-120b` and defines `isro-rag-fallback` as `groq/openai/gpt-oss-20b`. Router settings request two retries and a fallback from `isro-rag` to `isro-rag-fallback`. Both routes use the same `GROQ_API_KEY` environment variable. The API call is routed to Groq, so model inference is not local even though the LiteLLM gateway runs in Docker locally.

For technical responses, `generate_node()` concatenates retrieved strings up to a limit of 25,000 characters (not tokens), then builds a prompt containing technical context, conversation history, and the latest user message. If adding the next document would exceed the limit, it stops adding later documents. The prompt asks the model to answer using the technical context but does not require citations or an explicit abstention when context is irrelevant. There is no retrieval relevance threshold, output validator, or citation resolver in this path.

The responder calls `llm.invoke(prompt, temperature=0.1, config=config)` and returns `.content` as `final_answer`, plus an assistant message. The effective provider-side temperature behavior is not independently verified here. Exceptions from the responder are logged and re-raised.

## 10. LangChain and LangGraph

LangChain is used for `ChatOpenAI` and `RunnableConfig`. LangGraph is used for a `StateGraph` with the `AgentState` TypedDict.

Nodes:

1. `planner`: validated route (`conversational`, `retrieval`, or `out_of_scope`) and optional search query.
2. `retriever`: dense Qdrant retrieval and FlashRank reranking.
3. `responder`: LLM answer generation, fixed out-of-scope decline, or fixed invalid-planner fallback. The graph registers this same responder function under route-specific node names so `/graph` displays each branch.

Edges: planner → retriever → responder for retrieval; planner → conversation response, out-of-scope response, or planner fallback for the other routes. Each route-specific response node then ends. No tools, external tool-calling loop, retrieval relevance gate, or answer validation node is registered.

`AgentState.messages` uses `Annotated[List[dict], operator.add]`, so new user and assistant messages append to the saved thread history. Other fields are strings or lists as declared. `retrieval_candidates` retains raw Qdrant results. `MemorySaver` is process memory; there is no external checkpointer, cache implementation, or answer-cache key lookup.

## 11. Guardrails and evaluation

The planner implements topic routing and validates its JSON result. Out-of-scope requests receive a fixed decline, and malformed planner results receive a fixed rephrase response. These checks do not constitute general safety guardrails. No separate input-size policy, prompt-injection detector, PII filter, retrieval relevance threshold, source citation enforcement, groundedness check, or general output validation is implemented. The NeMo guardrail import, startup hook, and request gate were removed from `app/main.py`.

No evaluation dataset, retrieval metric computation, answer grading, or evaluation command was found. The top FlashRank score is logged but not calibrated or used to decide whether to answer.

## 12. Observability

### Pydantic Logfire

Logfire is explicitly configured in two paths:

- `app/ingestion/processor.py` calls `logfire.configure(service_name="enterprise-ingestion-service", send_to_logfire=True)` and `logfire.instrument_requests()` at module import.
- `app/agents/runner.py` calls `logfire.configure(service_name="enterprise-rag-agent", send_to_logfire=True)` at module import.
- `app/main.py` loads `.env` and configures Logfire with `LOGFIRE_TOKEN` before importing the graph.

Logfire spans/log calls also appear in PDF/HTML/text/Office loaders, chunking, embeddings, planner, retriever, reranker, Qdrant error handling, and responder. These calls include filenames, query strings, intent decisions, counts, durations, and errors in source code. Exact exported fields and retention depend on runtime Logfire configuration and were not independently inspected. No Logfire persistence backend is configured in the repository.

### Langfuse

`run_question()` in `app/agents/runner.py` requires `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, constructs a Langfuse client using `LANGFUSE_BASE_URL`, passes `CallbackHandler()` in the LangGraph invoke callback config, sets `run_name="isro-rag-question"`, and calls `get_client().flush()` in `finally`. The FastAPI `/query` path does not attach a Langfuse callback.

Planner and responder pass the runnable config to their `.invoke()` calls, allowing LangChain callbacks to propagate to those model calls. Langfuse is set up in the question runner; ingestion does not initialize a Langfuse callback. The local Langfuse Compose project configures Postgres, ClickHouse, MinIO, and Redis. The repository establishes a configured self-hosted stack but does not, by itself, prove containers are currently running.

User-provided terminal output and a dashboard screenshot in this conversation showed a question run and Langfuse observations on 2026-12-22. This is user-provided runtime evidence, not a fresh service-health check performed while writing this document. Whether token counts/costs are present for every model response is **NOT OPERATIONALLY VERIFIED**.

### Other logging packages

`loguru` is listed in `requirements.txt` but no application import or use was found. Python's standard `logging` module was not found in app source. LiteLLM logging is not explicitly configured in the Compose or LiteLLM YAML beyond normal container output.

## 13. Configuration and dependencies

### Environment variables referenced by implementation/configuration

Only names are listed here; values are intentionally omitted.

| Variables | Use verified in code/config |
|---|---|
| `QDRANT_URL`, `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | Retrieval settings; ingestion directly reads only `QDRANT_URL` and does not pass an API key. |
| `LITELLM_BASE_URL`, `LITELLM_MASTER_KEY`, `LITELLM_MODEL` | Application gateway client, with defaults described above. |
| `GROQ_API_KEY`, `LITELLM_MASTER_KEY` | LiteLLM Compose and model config. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, `LANGFUSE_HOST` | Langfuse runner/config; base URL falls back to host, then localhost. |
| `LANGFUSE_NEXTAUTH_SECRET`, `LANGFUSE_POSTGRES_PASSWORD`, `LANGFUSE_SALT`, `LANGFUSE_ENCRYPTION_KEY`, `LANGFUSE_CLICKHOUSE_PASSWORD`, `LANGFUSE_MINIO_PASSWORD`, `LANGFUSE_REDIS_PASSWORD` | Langfuse Compose substitutions. |
| `GEMINI_API_KEY` | Read into settings but unused by current embedding or model code. |

The actual `.env` is excluded by `.gitignore`; its values are not documented. `.env.example` does not include `QDRANT_URL`/`QDRANT_API_KEY`, `LANGFUSE_BASE_URL`, or `LOGFIRE_TOKEN`, although code or the user runtime setup references these names. It does include Langfuse host and Compose secret placeholders.

### Dependency evidence

| Dependency group/examples | Evidence status |
|---|---|
| `python-dotenv` | Imported and used by `app/config.py`. |
| `langchain`, `langgraph`, `langchain-openai` | Imported and used by graph, nodes, and gateway. |
| `langfuse` | Imported and used by `app/agents/runner.py`. |
| `logfire` | Imported and used across ingestion and Q&A modules. |
| `qdrant-client` | Imported and used for collection operations and vector queries. |
| `sentence-transformers`, `huggingface-hub`, `tokenizers` | Imported and used by embedding/chunking code. |
| `chonkie`, `markdown-it-py` | Imported and used by chunking code. |
| `flashrank` | Imported and used by reranking service. |
| `docling` | Imported and used by the active PDF parser. |
| `beautifulsoup4` | Imported and used by HTML parsing. |
| `unstructured` | Imported and used by Office parsing. |
| `pdfplumber` | Dynamically imported only in `fallback_pdf.py`, which is not called by the processor. |
| `pypdf` | Imported by `fallback_pdf.py`, but absent from `requirements.txt`; that fallback module is not on the current processor path. |
| Scrapy, Playwright, trafilatura, requests, FastAPI, Uvicorn, Loguru, Gemini packages, PyMuPDF, python-docx/python-pptx, pandas, pyarrow, Pillow, ImageHash | Present in `requirements.txt` but no direct application use was found in inspected source, except that `logfire.instrument_requests()` requests instrumentation. Their presence alone does not establish a project feature. |
| `numpy`, `torch`, `transformers`, `safetensors` | Listed in `requirements.txt`; no direct application import was found for these names. Some may be used internally by imported packages, which was not audited. |

## 14. Infrastructure

### LiteLLM Compose

`infra/docker-compose.yml` defines one `litellm` service using image tag `ghcr.io/berriai/litellm:v1.114.1`. It runs with `infra/litellm/config.yaml` mounted read-only, publishes `127.0.0.1:4000:4000`, receives `GROQ_API_KEY` and `LITELLM_MASTER_KEY`, and has `restart: unless-stopped`. No LiteLLM database or volume is declared.

### Langfuse Compose

`infra/langfuse/docker-compose.yml` defines `langfuse-web`, `langfuse-worker`, Postgres 17, ClickHouse `26.3.62.3`, MinIO, and Redis 7. The web UI binds to `127.0.0.1:3000`; MinIO ports bind to `127.0.0.1:9090` and `127.0.0.1:9091`. Named volumes are declared for Postgres, ClickHouse data/logs, MinIO, and Redis. Web and worker depend on healthy backing services. `CLICKHOUSE_CLUSTER_ENABLED` is set to false.

These are configuration facts only. Current service health was not checked as part of creating this document.

### Qdrant

No Qdrant Compose service or Docker volume configuration is checked in. `Commands.md` starts the first existing container found by image ancestor; this does not identify or verify its volume, data, or collection. Qdrant deployment and storage location are **NOT FOUND** in repository infrastructure files.

## 15. Execution walkthroughs

### Ingest local files

`python -m app.ingestion.processor <path> [source_type] [--wipe]` enters the CLI block, validates path existence, and calls `run_universal_ingestion()`. The default directory string in source is `DATA`, while the checked-in input directory is lowercase `data`; callers should pass an actual path. With a directory containing no subdirectories and no explicit source type, source type is inferred from the base directory name (`true`, `noisy`, or `general`). For the checked-in `data/raw/pdfs` path, the code’s fallback is `general`.

The processor creates a collection only when it does not exist, then walks immediate files in the selected directory and processes supported extensions. `--wipe` deletes the collection first. The processor does not recurse into nested directories inside `process_directory()`; `run_universal_ingestion()` handles one level by iterating subdirectories.

### Ask a question

`run_question(question, thread_id="local-rag-test")` checks Langfuse key presence, initializes Langfuse, and invokes `rag_agent` with an initial state and callback config. The planner returns one of three validated routes plus a search query for retrieval. Conversational, out-of-scope, and invalid-result routes skip Qdrant; retrieval embeds the rewritten query, searches 15 Qdrant points, reranks candidate text, and keeps up to five. The responder generates a model answer for conversational or retrieval requests and returns fixed messages for out-of-scope or invalid planner results. The runner flushes Langfuse before returning the graph state.

`POST /query` runs the graph and returns JSON with the question, active `thread_id`, answer, plan, status, selected documents, planner route, executed node names, Qdrant candidates, reranked chunks, and available retrieval/model metadata. `POST /query/stream` uses the same graph and returns Server-Sent Events: route and node events, actual `ChatOpenAI.stream()` answer chunks surfaced by LangGraph's `messages` stream mode, the retriever's actual candidate/selected chunks, and a final completion event with the normal response metadata. On generation errors it sends an SSE error event; the client can retain partial text and offer retry. Candidate chunk metadata is limited to fields stored in Qdrant (`point_id`, `source`, `source_type`, `document_id`, and `chunk_index`) plus the Qdrant score; page numbers are not available from the current ingestion payload. Retrieval metadata identifies the dense Qdrant then FlashRank path and reports actual candidate and retained counts. Provider token usage/model are included only when the response object supplies them. The request model defaults `thread_id` to `default_user`, so callers can omit it; same-ID calls share memory until the server process restarts. `GET /graph` renders the graph topology as a PNG. The API request path does not use Langfuse callbacks. Qdrant failures propagate to the API error response instead of appearing as an empty successful search.

The static frontend uses the API base URL in `frontend/js/config.js` (default `http://127.0.0.1:8000`) and keeps a generated thread ID in `sessionStorage`, so turns in the same browser tab share graph memory. It reads `/query/stream` with Fetch and a `ReadableStream` reader, appends answer chunks as they arrive, then performs a final complete Markdown render. FastAPI CORS allows `localhost:5500` and `127.0.0.1:5500`. Serve `frontend/` on port 5500 and start FastAPI on port 8000. Markdown output is sanitized with DOMPurify; rendering, highlighting, and math scripts are loaded from jsDelivr, so those display features require CDN access. The frontend has no mock-answer fallback.

`Commands.md` contains the current PowerShell invocation for a sample traced question. It does not currently document an ingestion command.

## 16. Implementation status and unknowns

| Component | Status | Evidence/limit |
|---|---|---|
| Local document parsers | VERIFIED | Implementations exist for PDF, HTML, text, and Office formats. |
| Web crawling/downloading | NOT IMPLEMENTED | No application acquisition code found; only dependencies are listed. |
| Chunking | VERIFIED | Markdown-aware recursive chunker and numerical budgets are explicit in source. |
| Local embeddings | VERIFIED | SentenceTransformer model ID and encode settings are explicit; exact current downloaded model files not inspected. |
| Qdrant collection schema | PARTIALLY VERIFIED | New collection creation sets dynamic model dimension and cosine; actual existing collection schema/content not inspected. |
| Qdrant operational state/storage | NOT OPERATIONALLY VERIFIED | No Qdrant service definition; endpoint is external environment configuration. |
| Dense retrieval | VERIFIED | Qdrant `query_points`, no filter, caller asks for 15. |
| Hybrid/sparse retrieval | NOT IMPLEMENTED | No sparse or lexical retrieval path found. |
| Reranking | PARTIALLY VERIFIED | FlashRank call and top-five behavior are present; exact runtime model is not explicit in constructor. |
| Relevance gate/abstention | NOT IMPLEMENTED | Rerank scores do not affect routing or response generation. |
| Citation generation | NOT IMPLEMENTED | Source metadata is dropped before response generation; no citation prompt/formatter. |
| LangGraph Q&A | VERIFIED | Graph and node routing are explicit. |
| In-process conversation history | VERIFIED | `MemorySaver` uses thread IDs and the message reducer appends turns; FastAPI defaults to `default_user`. Memory is lost when the process restarts. |
| Persistent chat history | NOT IMPLEMENTED | No database-backed or external checkpointer is configured. |
| Planner route validation | VERIFIED | JSON output is validated; malformed results take the undecided fallback. Correctness of the LLM's classification is not guaranteed. |
| General safety guardrails | PARTIALLY IMPLEMENTED | Topic routing and fixed out-of-scope/fallback responses exist; injection, privacy, evidence sufficiency, and output checks do not. |
| Answer cache | NOT IMPLEMENTED | No cache lookup/store found. |
| LiteLLM/Groq routing | VERIFIED in configuration | Mapping and fallback are configured; current remote provider health not checked. |
| Logfire setup | VERIFIED in source | Configured in ingestion and runner; current remote delivery/retention not freshly checked. |
| Langfuse setup | VERIFIED in source | Runner initializes a client and callback and flushes; user-provided screenshot showed observations, but current service state was not checked during documentation. |
| API and frontend integration | VERIFIED in source | `/query` returns JSON metadata; `/query/stream` streams graph/LLM events; frontend consumes the stream with a per-tab thread ID. Live connected Qdrant/provider behavior was not verified by this documentation update. |
| Automated tests | NOT FOUND | No test files found in inspected repository listing. |

### Important configuration mismatches

- Ingestion reads `QDRANT_URL` directly and does not pass `QDRANT_API_KEY`, while retrieval reads both from `settings` and supports a `QDRANT_CLUSTER_ENDPOINT` fallback.
- Qdrant variables are absent from `.env.example`.
- `fallback_pdf.py` is not used by the active processor and imports `pypdf`, which is not declared in `requirements.txt`.
- `GEMINI_API_KEY` and Gemini packages are present in settings/dependencies but are not used for embeddings; the active embedding implementation is local SentenceTransformers.
- `responder.py` uses only retrieved text, not the source and score fields returned by Qdrant.
- Notes describe plans/tools (including Portkey, LangSmith, guardrails, parent-child retrieval) that are not evidence of current implementation.

## 17. Revision history

| Date | Change |
|---|---|
| 2026-12-22 | Initial repository-based technical documentation. Runtime claims are qualified; secrets are omitted. |
| 2026-12-23 | Updated API, planner routing and validation, graph branches, and in-process conversation memory to match the current source. |
