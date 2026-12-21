"""Local, Markdown-aware parent and child chunking for ingestion."""

import re
from bisect import bisect_left, bisect_right
from functools import cache
from threading import Lock
from typing import Iterator, List, cast

import logfire
from chonkie import (
    AutoTokenizer,
    RecursiveChunker,
    RecursiveLevel,
    RecursiveRules,
    TokenizerProtocol,
)
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock
from tokenizers import Tokenizer

from app.services.embeddings import EMBEDDING_MODEL_ID

_PARENT_SIZE = 1536
_CHILD_SIZE = 384
_OVERLAP = 32
_MIN_CHILD_SIZE = 64
_HEADING_BUDGET = 32
_init_lock = Lock()


def _math_block(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Keep display math together, including equations with blank lines."""
    if state.is_code_block(start):
        return False
    opening = state.bMarks[start] + state.tShift[start]
    marker = state.src[opening : min(opening + 2, state.eMarks[start])]
    closing = {"$$": "$$", r"\[": r"\]"}.get(marker)
    if closing is None:
        return False

    for line in range(start, end):
        content_start = opening + 2 if line == start else state.bMarks[line]
        content = state.src[content_start : state.eMarks[line]]
        if content.rstrip().endswith(closing):
            if not silent:
                state.line = line + 1
                state.push("math_block", "math", 0).map = [start, state.line]
            return True
    return False


_markdown = MarkdownIt("commonmark").enable("table")
_markdown.block.ruler.after("fence", "math_block", _math_block, {"alt": ["paragraph"]})


@cache
def _resources() -> tuple[Tokenizer, RecursiveChunker, RecursiveChunker, int]:
    try:
        tokenizer_path = hf_hub_download(
            EMBEDDING_MODEL_ID, "tokenizer.json", local_files_only=True
        )
    except LocalEntryNotFoundError:
        tokenizer_path = hf_hub_download(EMBEDDING_MODEL_ID, "tokenizer.json")
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    # Chonkie accepts its own adapter at runtime, although its protocol omits it.
    adapter = cast(TokenizerProtocol, AutoTokenizer(tokenizer))
    # Source offsets handle the final token split without decoding away Markdown.
    rules = RecursiveRules(
        [
            RecursiveLevel(delimiters=["\n\n"]),
            RecursiveLevel(delimiters=["\n"]),
            RecursiveLevel(delimiters=[". ", "! ", "? "]),
            RecursiveLevel(whitespace=True),
        ]
    )
    child_limit = _CHILD_SIZE - tokenizer.num_special_tokens_to_add(False)
    parent = RecursiveChunker(adapter, _PARENT_SIZE, rules, min_characters_per_chunk=1)
    child = RecursiveChunker(
        adapter,
        child_limit - _OVERLAP - _HEADING_BUDGET - 4,
        rules,
        min_characters_per_chunk=1,
    )
    return tokenizer, parent, child, child_limit


def _markdown_boundaries(
    text: str,
) -> tuple[list[int], list[int], list[str], dict[int, tuple[int, int]]]:
    line_offsets = [0, *(match.end() for match in re.finditer("\n", text))]
    line_offsets.append(len(text))

    boundaries = [0]
    heading_starts = []
    headings = []
    tables = {}
    after_heading = False
    for token in _markdown.parse(text):
        if token.level != 0 or token.map is None:
            continue
        start, end = (line_offsets[line] for line in token.map)
        if not after_heading and start > boundaries[-1]:
            boundaries.append(start)
        after_heading = token.type == "heading_open"
        if after_heading:
            heading_starts.append(start)
            headings.append(text[start:end].rstrip("\n"))
        elif token.type == "table_open":
            tables[start] = (line_offsets[token.map[0] + 2], end)
    boundaries.append(len(text))
    return boundaries, heading_starts, headings, tables


def _split_blocks(
    text: str,
    boundaries: list[int],
    chunker: RecursiveChunker,
    tokenizer: Tokenizer,
    limit: int,
) -> Iterator[str]:
    """Pack complete Markdown blocks and recursively split oversized ones."""
    count = chunker.tokenizer.count_tokens
    pending = ""
    for start, end in zip(boundaries, boundaries[1:]):
        block = text[start:end]
        oversized = count(block) > limit
        parts = (chunk.text for chunk in chunker.chunk(block)) if oversized else (block,)
        for part in parts:
            if count(pending + part) <= limit:
                pending += part
                continue
            if oversized and 0 < count(pending) < _MIN_CHILD_SIZE:
                # Keep a short preface with the start of the oversized block.
                offsets = tokenizer.encode(part, add_special_tokens=False).offsets
                room = limit - count(pending)
                if room < len(offsets):
                    boundary = offsets[room][0] + 1
                    cut = part.rfind("\n", 0, boundary) + 1 or part.rfind(" ", 0, boundary) + 1
                    if cut and count(pending + part[:cut]) <= limit:
                        pending += part[:cut]
                        part = part[cut:]
            if pending:
                yield pending
            # Split by source offsets if Chonkie reaches an unbroken token run.
            while count(part) > limit:
                offsets = tokenizer.encode(part, add_special_tokens=False).offsets
                cut = max(1, offsets[limit][0])
                while count(part[:cut]) > limit:
                    cut //= 2
                yield part[:cut]
                part = part[cut:]
            pending = part
    if pending:
        yield pending


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """Return ordered child chunks using the embedding model's tokenizer.

    `chunk_size` is accepted for backward compatibility. Parent and child budgets
    are fixed at 1536 and 384 tokens, respectively. The child budget includes
    the model's special tokens. The tokenizer file is cached after the first download.
    """
    valid_chunks: List[str] = []
    if not text or not text.strip():
        return valid_chunks

    with logfire.span("Markdown Hierarchical Chunking"):
        with _init_lock:
            tokenizer, parent_chunker, child_chunker, child_limit = _resources()
        count = child_chunker.tokenizer.count_tokens
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        boundaries, heading_starts, headings, tables = _markdown_boundaries(text)
        table_starts = list(tables)
        heading_budget = min(_HEADING_BUDGET, max(map(count, headings), default=0))
        body_limit = child_limit - _OVERLAP - heading_budget - 4

        def render(body: str, start: int, overlap: str) -> str:
            body = body.strip("\n")
            prefix = overlap + "\n\n" if overlap else ""
            if count(prefix + body) > child_limit:
                prefix = ""
            result = prefix + body
            table_index = bisect_right(table_starts, start) - 1
            if table_index >= 0:
                table_start = table_starts[table_index]
                header_end, table_end = tables[table_start]
                if header_end <= start < table_end and text[start - 1] == "\n":
                    with_header = prefix + text[table_start:header_end] + body
                    if count(with_header) <= child_limit:
                        result = with_header
            heading_index = bisect_right(heading_starts, start) - 1
            if heading_index >= 0 and not body.startswith(headings[heading_index]):
                with_heading = headings[heading_index] + "\n\n" + result
                if count(with_heading) <= child_limit:
                    return with_heading
            return result

        def tail(body: str) -> str:
            body = body.rstrip()
            offsets = tokenizer.encode(body, add_special_tokens=False).offsets
            for start, _ in offsets[-_OVERLAP:]:
                overlap = body[start:].strip()
                if count(overlap) <= _OVERLAP:
                    return overlap
            return ""

        parent_start = 0
        parent_count = 0
        for parent in _split_blocks(
            text, boundaries, parent_chunker, tokenizer, _PARENT_SIZE
        ):
            parent_count += 1
            parent_end = parent_start + len(parent)
            inner = boundaries[
                bisect_right(boundaries, parent_start) : bisect_left(
                    boundaries, parent_end
                )
            ]
            child_boundaries = [0, *(position - parent_start for position in inner), len(parent)]
            bodies = (parent,) if count(parent) <= child_limit else _split_blocks(
                parent, child_boundaries, child_chunker, tokenizer, body_limit
            )
            start, body, overlap = parent_start, "", ""
            for following in bodies:
                if not body.strip() or (
                    min(count(body), count(following)) < _MIN_CHILD_SIZE
                    and count(overlap + "\n\n" + body + following) <= child_limit
                ):
                    body += following
                    continue
                valid_chunks.append(render(body, start, overlap))
                start += len(body)
                body, overlap = following, tail(body)
            if body.strip():
                valid_chunks.append(render(body, start, overlap))
            parent_start = parent_end

        logfire.info(
            "Created {child_count} child chunks from {parent_count} parent chunks",
            child_count=len(valid_chunks),
            parent_count=parent_count,
        )
    return valid_chunks
