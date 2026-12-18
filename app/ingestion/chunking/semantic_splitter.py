"""Local semantic chunking and payload-only Qdrant ingestion for cleaned text."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_DIRECTORIES = (
    PROJECT_ROOT / "data" / "cleaned" / "pdf_text" / "imp_docs",
    PROJECT_ROOT / "data" / "cleaned" / "pdf_text" / "scraped_pdf_text",
)
MODEL_NAME = "BAAI/bge-m3"
MODEL_PATH = os.getenv("BGE_M3_MODEL_PATH", MODEL_NAME)
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "isro_documents")

TARGET_CHUNK_TOKENS = int(os.getenv("CHUNK_TARGET_TOKENS", "500"))
MIN_CHUNK_TOKENS = int(os.getenv("CHUNK_MIN_TOKENS", "150"))
MAX_CHUNK_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "800"))
OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))
SIMILARITY_THRESHOLD = float(os.getenv("CHUNK_SIMILARITY_THRESHOLD", "0.55"))
EMBEDDING_BATCH_SIZE = 32
QDRANT_BATCH_SIZE = 128
POINT_NAMESPACE = uuid.UUID("e5108f8e-94cf-4c3b-b6e8-07b183602a2b")


@dataclass(frozen=True)
class _Sentence:
    text: str
    token_count: int
    paragraph: int


_model: Any | None = None


def _get_model() -> Any:
    """Load BGE-M3 once; Sentence Transformers caches downloaded weights locally."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        try:
            # The model runs locally. On first use, Sentence Transformers fetches
            # its public weights and keeps them in the Hugging Face cache.
            _model = SentenceTransformer(MODEL_PATH)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {MODEL_PATH}. On first run, ensure Hugging Face model files can be downloaded, "
                "or set BGE_M3_MODEL_PATH to a local BGE-M3 model directory."
            ) from exc
        logger.info("Loaded sentence-transformer model %s for local inference", MODEL_PATH)
    return _model


def _token_ids(text: str, tokenizer: Any) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def _token_bounded_fragments(ids: list[int], tokenizer: Any) -> list[str]:
    fragments: list[str] = []
    start = 0
    while start < len(ids):
        end = min(start + MAX_CHUNK_TOKENS, len(ids))
        while True:
            fragment = tokenizer.decode(ids[start:end], skip_special_tokens=True).strip()
            fragment_ids = _token_ids(fragment, tokenizer)
            if len(fragment_ids) <= MAX_CHUNK_TOKENS:
                break
            end -= max(1, len(fragment_ids) - MAX_CHUNK_TOKENS)
            if end <= start:
                raise ValueError("Tokenizer could not split an oversized sentence below the chunk limit")
        if fragment and fragment_ids:
            fragments.append(fragment)
        start = end
    return fragments


def _split_sentences(text: str, tokenizer: Any) -> list[_Sentence]:
    """Split by paragraph and sentence; divide oversized sentences by model tokens."""
    sentences: list[_Sentence] = []
    for paragraph_index, paragraph in enumerate(re.split(r"\n\s*\n", text)):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip()]
        for part in parts:
            ids = _token_ids(part, tokenizer)
            if not ids:
                continue
            if len(ids) <= MAX_CHUNK_TOKENS:
                sentences.append(_Sentence(part, len(ids), paragraph_index))
                continue
            # Keep very long sentences within both the chunk limit and model context.
            for fragment in _token_bounded_fragments(ids, tokenizer):
                sentences.append(_Sentence(fragment, len(_token_ids(fragment, tokenizer)), paragraph_index))
    return sentences


def _semantic_groups(text: str, model: Any) -> list[list[_Sentence]]:
    sentences = _split_sentences(text, model.tokenizer)
    if not sentences:
        return []

    embeddings = model.encode(
        [sentence.text for sentence in sentences],
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    groups: list[list[_Sentence]] = []
    current: list[_Sentence] = []
    current_tokens = 0
    for index, sentence in enumerate(sentences):
        similarity = None
        if index:
            # Vectors are normalized, so their dot product is cosine similarity.
            similarity = float(embeddings[index - 1] @ embeddings[index])

        semantic_break = (
            current
            and current_tokens >= MIN_CHUNK_TOKENS
            and similarity is not None
            and similarity < SIMILARITY_THRESHOLD
        )
        target_reached = current and current_tokens >= TARGET_CHUNK_TOKENS
        exceeds_max = current and current_tokens + sentence.token_count > MAX_CHUNK_TOKENS
        if semantic_break or target_reached or exceeds_max:
            groups.append(current)
            current = []
            current_tokens = 0

        current.append(sentence)
        current_tokens += sentence.token_count

    if current:
        if groups and current_tokens < MIN_CHUNK_TOKENS:
            previous_tokens = sum(item.token_count for item in groups[-1])
            if previous_tokens + current_tokens <= MAX_CHUNK_TOKENS:
                groups[-1].extend(current)
            else:
                groups.append(current)
        else:
            groups.append(current)
    return groups


def _with_overlap(groups: list[list[_Sentence]]) -> list[list[_Sentence]]:
    """Prepend complete trailing sentences from the preceding chunk up to overlap size."""
    result: list[list[_Sentence]] = []
    for index, group in enumerate(groups):
        prefix: list[_Sentence] = []
        overlap_tokens = 0
        if index:
            for sentence in reversed(groups[index - 1]):
                if overlap_tokens + sentence.token_count > OVERLAP_TOKENS:
                    break
                prefix.insert(0, sentence)
                overlap_tokens += sentence.token_count
        while prefix and overlap_tokens + sum(s.token_count for s in group) > MAX_CHUNK_TOKENS:
            prefix.pop(0)
            overlap_tokens = sum(s.token_count for s in prefix)
        result.append(prefix + group)
    return result


def _document_id(path: Path) -> str:
    relative = path.relative_to(PROJECT_ROOT / "data" / "cleaned" / "pdf_text").as_posix()
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", path.stem).strip("_").lower() or "document"
    suffix = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{suffix}"


def _join_sentences(group: list[_Sentence]) -> str:
    parts = [group[0].text]
    for previous, current in zip(group, group[1:]):
        separator = "\n\n" if current.paragraph != previous.paragraph else " "
        parts.extend((separator, current.text))
    return "".join(parts).strip()


def _records_for_file(path: Path, model: Any) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        logger.exception("Failed to read source document %s", path)
        raise RuntimeError(f"Failed to read source document: {path}") from exc
    if not text:
        logger.info("Skipping empty text file %s", path)
        return []

    groups = _with_overlap(_semantic_groups(text, model))
    relative_path = path.relative_to(PROJECT_ROOT / "data" / "cleaned" / "pdf_text").as_posix()
    doc_id = _document_id(path)
    records: list[dict[str, Any]] = []
    for chunk_index, group in enumerate(groups, start=1):
        chunk_text = _join_sentences(group)
        token_count = len(_token_ids(chunk_text, model.tokenizer))
        chunk_id = f"{doc_id}_{chunk_index:04d}"
        records.append(
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "source_file": path.name,
                "source_path": relative_path,
                "chunk_index": chunk_index,
                "token_count": token_count,
                "text": chunk_text,
            }
        )
    logger.info("Generated %d chunks from %s", len(records), relative_path)
    return records


def _qdrant_client() -> Any:
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL)


def _store_payloads(records: list[dict[str, Any]]) -> None:
    if not records:
        logger.info("No chunks to store in Qdrant")
        return

    from qdrant_client.http.models import PointStruct

    client = _qdrant_client()
    try:
        collections = {item.name for item in client.get_collections().collections}
        if QDRANT_COLLECTION not in collections:
            client.create_collection(collection_name=QDRANT_COLLECTION, vectors_config={})
            logger.info("Created payload-only Qdrant collection %s", QDRANT_COLLECTION)
        else:
            info = client.get_collection(QDRANT_COLLECTION)
            vectors = info.config.params.vectors
            if vectors not in ({}, None):
                raise RuntimeError(
                    f"Existing Qdrant collection {QDRANT_COLLECTION!r} requires vectors; "
                    "it was left unchanged. Use a payload-only collection for this ingestion."
                )

        for start in range(0, len(records), QDRANT_BATCH_SIZE):
            batch = records[start : start + QDRANT_BATCH_SIZE]
            points = [
                PointStruct(
                    id=str(uuid.uuid5(POINT_NAMESPACE, record["chunk_id"])),
                    vector={},
                    payload=record,
                )
                for record in batch
            ]
            client.upsert(collection_name=QDRANT_COLLECTION, points=points, wait=True)
        logger.info("Stored %d payload-only points in Qdrant collection %s", len(records), QDRANT_COLLECTION)
    except Exception:
        logger.exception("Qdrant payload storage failed for collection %s", QDRANT_COLLECTION)
        raise
    finally:
        client.close()


def chunk_and_store_documents() -> list[dict[str, Any]]:
    """Chunk all cleaned text files, store payloads in Qdrant, and return their records."""
    if not (0 < MIN_CHUNK_TOKENS <= TARGET_CHUNK_TOKENS <= MAX_CHUNK_TOKENS):
        raise ValueError("Chunk token sizes must satisfy 0 < minimum <= target <= maximum")
    if OVERLAP_TOKENS < 0 or OVERLAP_TOKENS >= MAX_CHUNK_TOKENS:
        raise ValueError("Overlap tokens must be non-negative and smaller than maximum chunk size")
    if not 0 <= SIMILARITY_THRESHOLD <= 1:
        raise ValueError("Similarity threshold must be between 0 and 1")

    files: list[tuple[Path, Path]] = []
    for root in INPUT_DIRECTORIES:
        if not root.is_dir():
            raise FileNotFoundError(f"Required input directory does not exist: {root}")
        files.extend((path, root) for path in sorted(root.rglob("*.txt")) if path.is_file())
    logger.info("Discovered %d text files across both input directories", len(files))

    model = _get_model()
    records: list[dict[str, Any]] = []
    for path, root in files:
        logger.info("Processing %s", path)
        records.extend(_records_for_file(path, model))

    _store_payloads(records)
    return records


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    records = chunk_and_store_documents()
    logger.info("Ingestion complete: returned %d chunk records", len(records))


if __name__ == "__main__":
    main()
