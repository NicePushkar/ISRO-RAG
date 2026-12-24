# Start local ISRO RAG services

Run these commands from the project root (`D:\Pushkar\ISRO_RAG`) with Docker Desktop running.

## 1. Start the existing Qdrant container

This starts the existing container so its current vectors, chunks, and metadata remain available. It does not create a new database.

```powershell
$qdrantContainer = docker ps -aq --filter "ancestor=qdrant/qdrant" | Select-Object -First 1
if (-not $qdrantContainer) { throw "No existing container using the qdrant/qdrant image was found." }
docker start $qdrantContainer
```

## 2. Start Langfuse

```powershell
docker compose --env-file .env -f infra/langfuse/docker-compose.yml up -d
```

## 3. Start LiteLLM

```powershell
docker compose --env-file .env -f infra/docker-compose.yml up -d
```

## Check status

```powershell
docker ps
docker compose --env-file .env -f infra/langfuse/docker-compose.yml ps
docker compose --env-file .env -f infra/docker-compose.yml ps
```

Qdrant is configured through `QDRANT_URL` and `QDRANT_API_KEY` in `.env`. Open Langfuse at <http://localhost:3000> and LiteLLM at <http://localhost:4000>.

Set `LOGFIRE_TOKEN` in `.env` to send application logs to Logfire. Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to record API and CLI graph/model traces in the configured Langfuse project; both `/query` and `/query/stream` flush their traces when each request ends.

## Run the RAG API and frontend

Run these steps in order from `D:\Pushkar\ISRO_RAG`. Keep both PowerShell terminals open while using the UI.

### 1. Start the API

In the first PowerShell terminal:

```powershell
cd D:\Pushkar\ISRO_RAG
.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Wait until Uvicorn prints `Application startup complete`.

### 2. Start the frontend

Open a second PowerShell terminal and run:

```powershell
cd D:\Pushkar\ISRO_RAG
python -m http.server 5500 --bind 127.0.0.1 --directory .\frontend
```

### 3. Open the UI

Go to <http://127.0.0.1:5500/>. The frontend sends questions to the API at `http://127.0.0.1:8000`. Stop either server with `Ctrl+C` when finished.

## Run one traced RAG question

Set the full Langfuse project secret and public keys in `.env`, then run:

```powershell
python -c "from app.agents.runner import run_question; r=run_question('According to the ISRO documents, what were Chandrayaan-3 mission objectives and what did its lander and rover instruments measure?'); print('Plan:',r['plan']); print('Retrieved chunks:',len(r.get('documents',[]))); print(r['final_answer'])"
```

The Langfuse trace includes the graph steps and nested planner/responder model calls. The command flushes trace events before it exits.


Frontend URL: http://127.0.0.1:5501/
