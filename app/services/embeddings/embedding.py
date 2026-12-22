"""Local embeddings for document ingestion."""

from threading import Lock

import logfire
from huggingface_hub.errors import LocalEntryNotFoundError
from sentence_transformers import SentenceTransformer

from app.services.embeddings import EMBEDDING_MODEL_ID


_BATCH_SIZE = 32
_model: SentenceTransformer | None = None
_model_lock = Lock()


def _get_model() -> SentenceTransformer:
    global _model
    with _model_lock:
        if _model is None:
            with logfire.span("Load Embedding Model", model=EMBEDDING_MODEL_ID):
                try:
                    _model = SentenceTransformer(EMBEDDING_MODEL_ID, local_files_only=True)
                except (LocalEntryNotFoundError, OSError):
                    _model = SentenceTransformer(EMBEDDING_MODEL_ID)
        return _model


def get_embedding_dim() -> int:
    """Return the loaded model's output width for Qdrant collection creation."""
    dimension = _get_model().get_embedding_dimension()
    if dimension is None:
        raise RuntimeError(f"Embedding dimension is unavailable for {EMBEDDING_MODEL_ID}")
    return dimension


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return one normalized dense vector per input, in the original order."""
    if not texts:
        return []

    with logfire.span("Embed Texts", text_count=len(texts), batch_size=_BATCH_SIZE):
        embeddings = _get_model().encode(
            texts,
            batch_size=_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Embed one search query with BGE's recommended retrieval instruction."""
    return embed_texts([f"Represent this sentence for searching relevant passages: {query}"])[0]
