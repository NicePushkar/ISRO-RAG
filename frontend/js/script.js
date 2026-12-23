const form = document.querySelector("#questionForm");
const input = document.querySelector("#questionInput");
const sendButton = document.querySelector("#sendButton");
const charCount = document.querySelector("#charCount");
const emptyState = document.querySelector("#emptyState");
const messageList = document.querySelector("#messageList");
const apiBaseUrl = String(window.RAG_CONFIG?.apiBaseUrl || "").replace(/\/+$/, "");
const threadStorageKey = "isro-rag-thread-id";

function getThreadId() {
  try {
    let threadId = sessionStorage.getItem(threadStorageKey);
    if (!threadId) {
      threadId = crypto.randomUUID();
      sessionStorage.setItem(threadStorageKey, threadId);
    }
    return threadId;
  } catch {
    return crypto.randomUUID();
  }
}

const threadId = getThreadId();

function updateComposer() {
  sendButton.disabled = !input.value.trim() || input.disabled;
  charCount.textContent = `${input.value.length} / ${input.maxLength}`;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
}

function formatTime() {
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(new Date());
}

function createMessage(role) {
  const item = document.createElement("li");
  item.className = `message ${role}`;
  const avatar = document.createElement("span");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "assistant" ? "R" : "Y";

  const content = document.createElement("div");
  content.className = "message-content";
  const meta = document.createElement("div");
  meta.className = "message-meta";
  const speaker = document.createElement("strong");
  speaker.textContent = role === "assistant" ? "Research assistant" : "You";
  const time = document.createElement("time");
  time.dateTime = new Date().toISOString();
  time.textContent = formatTime();
  meta.append(speaker, time);
  content.append(meta);
  item.append(avatar, content);
  messageList.append(item);
  item.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return { item, content };
}

function addUserMessage(text) {
  const { content } = createMessage("user");
  const paragraph = document.createElement("p");
  paragraph.className = "message-text";
  paragraph.textContent = text;
  content.append(paragraph);
}

function showLoading() {
  const { item, content } = createMessage("assistant");
  const label = document.createElement("p");
  label.className = "processing-label";
  label.textContent = "Working through the collection…";
  const typing = document.createElement("span");
  typing.className = "typing-indicator";
  typing.setAttribute("role", "status");
  typing.setAttribute("aria-label", "Waiting for the RAG response");
  typing.innerHTML = "<span></span><span></span><span></span>";
  content.append(label, typing);
  return item;
}

function renderMarkdown(markdown, target) {
  if (!window.marked?.parse || !window.DOMPurify?.sanitize) {
    const fallback = document.createElement("pre");
    fallback.className = "markdown-unavailable";
    fallback.textContent = markdown;
    target.replaceChildren(fallback);
    return;
  }

  const rawHtml = window.marked.parse(markdown, { gfm: true, breaks: false });
  target.innerHTML = window.DOMPurify.sanitize(rawHtml, { USE_PROFILES: { html: true } });

  target.querySelectorAll("a[href]").forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });

  target.querySelectorAll("pre code").forEach((code) => {
    if (window.hljs) window.hljs.highlightElement(code);
    const pre = code.parentElement;
    pre.classList.add("answer-code-block");
    const copy = document.createElement("button");
    copy.className = "copy-code-button";
    copy.type = "button";
    copy.textContent = "Copy";
    copy.setAttribute("aria-label", "Copy code block");
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = "Copied";
      } catch {
        copy.textContent = "Copy failed";
      }
      window.setTimeout(() => { copy.textContent = "Copy"; }, 1400);
    });
    pre.append(copy);
  });

  if (window.renderMathInElement) {
    window.renderMathInElement(target, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
      trust: false,
    });
  }
}

function addDefinition(list, label, value) {
  if (value === null || value === undefined || value === "") return;
  const row = document.createElement("div");
  row.className = "detail-row";
  const term = document.createElement("dt");
  term.textContent = label;
  const description = document.createElement("dd");
  description.textContent = typeof value === "object" ? JSON.stringify(value) : String(value);
  row.append(term, description);
  list.append(row);
}

function addDetailSection(parent, title, buildContent, open = false) {
  const section = document.createElement("details");
  section.className = "technical-section";
  section.open = open;
  const summary = document.createElement("summary");
  summary.textContent = title;
  const body = document.createElement("div");
  body.className = "technical-section-body";
  buildContent(body);
  section.append(summary, body);
  parent.append(section);
}

const nodeLabels = {
  planner: "Planner",
  retriever: "Retriever · Qdrant and reranking",
  responder: "Responder · retrieved context",
  conversation_response: "Conversational response",
  out_of_scope_response: "Out-of-scope response",
  planner_fallback: "Planner fallback",
};

function renderExecutionDetails(response, parent) {
  const hasRoute = Array.isArray(response.execution_nodes) && response.execution_nodes.length > 0;
  const hasChunks = Array.isArray(response.retrieved_chunks) && response.retrieved_chunks.length > 0;
  const hasRetrieval = response.retrieval_metadata && Object.values(response.retrieval_metadata).some((value) => value !== null && value !== "");
  const hasModel = response.model_metadata && Object.values(response.model_metadata).some((value) => value !== null && value !== "");
  if (!hasRoute && !hasChunks && !hasRetrieval && !hasModel) return;

  const root = document.createElement("details");
  root.className = "rag-details";
  const summary = document.createElement("summary");
  summary.innerHTML = '<span>RAG Execution Details</span><span class="details-chevron" aria-hidden="true">⌄</span>';
  const sections = document.createElement("div");
  sections.className = "rag-details-content";
  root.append(summary, sections);

  if (hasRoute) {
    addDetailSection(sections, "LangGraph execution route", (body) => {
      const route = document.createElement("p");
      route.className = "route-choice";
      route.textContent = `Planner route: ${response.execution_route || "not returned"}`;
      body.append(route);
      const path = document.createElement("ol");
      path.className = "execution-path";
      response.execution_nodes.forEach((node) => {
        const step = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = nodeLabels[node] || node;
        const state = document.createElement("span");
        state.className = "executed-tag";
        state.textContent = "Executed";
        step.append(name, state);
        path.append(step);
      });
      body.append(path);
    }, true);
  }

  if (hasChunks) {
    addDetailSection(sections, `Retrieved chunks (${response.retrieved_chunks.length})`, (body) => {
      const selectedIds = new Set((response.selected_chunks || []).map((chunk) => chunk.point_id).filter(Boolean));
      response.retrieved_chunks.forEach((chunk, index) => {
        const card = document.createElement("details");
        card.className = "chunk-card";
        const cardSummary = document.createElement("summary");
        const summaryText = document.createElement("span");
        summaryText.textContent = chunk.source || `Retrieved chunk ${index + 1}`;
        cardSummary.append(summaryText);
        if (selectedIds.has(chunk.point_id)) {
          const retained = document.createElement("span");
          retained.className = "chunk-retained-tag";
          retained.textContent = "Used in answer";
          cardSummary.append(retained);
        }
        card.append(cardSummary);

        const chunkBody = document.createElement("div");
        chunkBody.className = "chunk-card-body";
        const text = document.createElement("p");
        text.className = "chunk-content";
        text.textContent = chunk.content || "No chunk text was returned.";
        chunkBody.append(text);
        const metadata = document.createElement("dl");
        metadata.className = "detail-list chunk-metadata";
        addDefinition(metadata, "Source", chunk.source);
        addDefinition(metadata, "Source type", chunk.source_type);
        addDefinition(metadata, "Document ID", chunk.document_id);
        addDefinition(metadata, "Chunk ID", chunk.point_id);
        addDefinition(metadata, "Chunk index", chunk.chunk_index);
        addDefinition(metadata, "Qdrant score", chunk.score);
        if (metadata.childElementCount) chunkBody.append(metadata);
        card.append(chunkBody);
        body.append(card);
      });
    });
  }

  if (hasRetrieval) {
    addDetailSection(sections, "Retrieval metadata", (body) => {
      const list = document.createElement("dl");
      list.className = "detail-list";
      addDefinition(list, "Query", response.retrieval_metadata.query);
      addDefinition(list, "Strategy", response.retrieval_metadata.strategy);
      addDefinition(list, "Candidates returned", response.retrieval_metadata.candidate_count);
      addDefinition(list, "Chunks retained", response.retrieval_metadata.selected_count);
      body.append(list);
    });
  }

  if (hasModel) {
    addDetailSection(sections, "Model and generation metadata", (body) => {
      const list = document.createElement("dl");
      list.className = "detail-list";
      addDefinition(list, "LLM alias", response.model_metadata.llm_alias);
      addDefinition(list, "Provider model", response.model_metadata.provider_model);
      addDefinition(list, "Embedding model", response.model_metadata.embedding_model);
      addDefinition(list, "Generation time", response.model_metadata.duration_ms === undefined ? null : `${response.model_metadata.duration_ms} ms`);
      addDefinition(list, "Token usage", response.model_metadata.token_usage);
      body.append(list);
    });
  }

  parent.append(root);
}

function addAnswerMessage(response) {
  const { content } = createMessage("assistant");
  const answerHeading = document.createElement("h2");
  answerHeading.className = "answer-heading";
  answerHeading.textContent = "Final answer";
  const answer = document.createElement("div");
  answer.className = "answer-markdown";
  renderMarkdown(response.answer, answer);
  content.append(answerHeading, answer);
  renderExecutionDetails(response, content);
}

function addErrorMessage(message, question) {
  const { content } = createMessage("assistant");
  const panel = document.createElement("div");
  panel.className = "request-error";
  const heading = document.createElement("strong");
  heading.textContent = "The request could not be completed";
  const description = document.createElement("p");
  description.textContent = message;
  const retry = document.createElement("button");
  retry.className = "retry-button";
  retry.type = "button";
  retry.textContent = "Retry question";
  retry.addEventListener("click", () => submitQuestion(question, false));
  panel.append(heading, description, retry);
  content.append(panel);
}

async function requestAnswer(question) {
  if (!apiBaseUrl) throw new Error("The API URL is not configured in frontend/js/config.js.");
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 180000);
  try {
    let response;
    try {
      response = await fetch(`${apiBaseUrl}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ q: question, thread_id: threadId }),
        signal: controller.signal,
      });
    } catch (error) {
      if (error.name === "AbortError") throw new Error("The RAG request timed out. Check the backend and try again.");
      throw new Error(`Could not reach the RAG API at ${apiBaseUrl}. Start FastAPI and try again.`);
    }

    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error(`The backend returned an invalid response (HTTP ${response.status}).`);
    }
    if (!response.ok) {
      const detail = typeof payload.detail === "string" ? payload.detail : `The backend returned HTTP ${response.status}.`;
      throw new Error(detail);
    }
    if (payload.status === "error") {
      throw new Error(payload.error || "The RAG request failed. Check the backend and try again.");
    }
    if (typeof payload.answer !== "string" || !payload.answer.trim()) {
      throw new Error("The backend did not return a final answer.");
    }
    return payload;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

async function submitQuestion(question, addUser = true) {
  const cleanQuestion = question.trim();
  if (!cleanQuestion || input.disabled) return;

  emptyState.hidden = true;
  if (addUser) addUserMessage(cleanQuestion);
  input.value = "";
  input.disabled = true;
  updateComposer();
  const loadingMessage = showLoading();

  try {
    const response = await requestAnswer(cleanQuestion);
    loadingMessage.remove();
    addAnswerMessage(response);
  } catch (error) {
    loadingMessage.remove();
    addErrorMessage(error.message || "The request failed. Please try again.", cleanQuestion);
  } finally {
    input.disabled = false;
    updateComposer();
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion(input.value);
});

input.addEventListener("input", updateComposer);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.dataset.question;
    updateComposer();
    form.requestSubmit();
  });
});

updateComposer();
