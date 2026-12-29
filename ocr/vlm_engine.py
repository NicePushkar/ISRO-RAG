"""Ollama vision inference for one image at a time."""

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "gemma4:e2b"
OLLAMA_URL = "http://localhost:11434/api/generate"
TIMEOUT_SECONDS = 600

PROMPT = """Transcribe and extract the document in this image as Markdown.
Preserve its meaning, wording, headings, paragraphs, lists, tables, numbers,
dates, names, and logical order. Include handwritten and printed content.
Do not summarize, explain, or add information. Mark unreadable content as
[Illegible]. Return only the Markdown document content."""


def extract_markdown(image_path: Path, model: str = MODEL) -> str:
    """Send an image directly to the local Ollama vision model."""
    payload = {
        "model": model,
        "prompt": PROMPT,
        "images": [base64.b64encode(image_path.read_bytes()).decode("ascii")],
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_ctx": 4096},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot connect to Ollama at localhost:11434: {error.reason}") from error

    markdown = result.get("response", "").strip()
    if not markdown:
        raise RuntimeError("Ollama returned an empty response")
    return markdown
