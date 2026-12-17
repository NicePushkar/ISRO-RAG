"""Clean extracted website Markdown by removing repeated and boilerplate text."""

import logging
import re
from collections import Counter
from pathlib import Path

from markdown_it import MarkdownIt

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

BASE_DIR = Path("data")
MARKDOWN_DIR = BASE_DIR / "extracted" / "markdown"
OUTPUT_DIR = BASE_DIR / "cleaned" / "web_page_text"

MIN_LINE_CHARS = 2
REPEAT_THRESHOLD = 4       # drop lines appearing >=N times in a doc (nav/footer)
OUTPUT_EXT = ".txt"        # change to ".md" if you prefer markdown output

BOILERPLATE_EXACT = {
    "skip to main content", "skip to content", "back to top",
    "share", "share this", "tweet", "pin it",
}

BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*(cookie|privacy|terms|legal|disclaimer)\b", re.I),
    re.compile(r"^\s*(follow us|subscribe|sign\s?(in|up)|log\s?in|register)\b", re.I),
    re.compile(r"^\s*share\s+(on|via|this)\b", re.I),
    re.compile(r"^\s*(all rights reserved|©|copyright)\b", re.I),
    re.compile(r"^\s*https?://\S+\s*$", re.I),     # URL-only lines
    re.compile(r"^\s*[\W_]+\s*$"),                 # punctuation/symbol-only
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# -----------------------------------------
# MARKDOWN → PLAIN TEXT
# -----------------------------------------

def _inline_to_text(token) -> str:
    """Extract readable text from an inline token, dropping images and URLs."""
    parts: list[str] = []
    for child in token.children or []:
        t = child.type
        if t in ("text", "code_inline"):
            parts.append(child.content)
        elif t in ("softbreak", "hardbreak"):
            parts.append("\n")
        elif t == "image":
            continue          # drop images entirely (alt text optional)
        # link_open / link_close / emphasis_* → ignore; inner text token carries content
    return "".join(parts)


def markdown_to_plain(md_text: str) -> str:
    md = MarkdownIt("commonmark").enable(["table", "strikethrough"])
    tokens = md.parse(md_text)
    out: list[str] = []
    for token in tokens:
        if token.type == "inline":
            out.append(_inline_to_text(token))
        elif token.type in (
            "paragraph_close", "heading_close",
            "list_item_close", "blockquote_close",
            "tr_close",
        ):
            out.append("\n")
        elif token.type in ("fence", "code_block"):
            out.append(token.content)
            out.append("\n")
    return "".join(out)


# -----------------------------------------
# LINE-LEVEL CLEANING
# -----------------------------------------

def strip_html(text: str) -> str:
    """Remove any HTML tags that leaked through the HTML→MD converter."""
    return re.sub(r"<[^>]+>", "", text)


def clean_text(raw_md: str) -> str:
    text = markdown_to_plain(raw_md)
    text = strip_html(text)

    lines = text.splitlines()
    counts = Counter(l.strip() for l in lines if l.strip())

    kept: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            kept.append("")
            continue
        if len(s) < MIN_LINE_CHARS:
            continue
        if s.lower() in BOILERPLATE_EXACT:
            continue
        if any(p.search(s) for p in BOILERPLATE_PATTERNS):
            continue
        if counts[s] >= REPEAT_THRESHOLD:
            continue
        kept.append(s)

    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)   # collapse blank runs
    return cleaned.strip()


# -----------------------------------------
# PER-FILE PROCESSING
# -----------------------------------------

def clean_file(md_path: Path) -> dict:
    rel = md_path.relative_to(MARKDOWN_DIR)
    out_path = (OUTPUT_DIR / rel).with_suffix(OUTPUT_EXT)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "file": str(md_path),
        "status": "ok",
        "chars_in": 0,
        "chars_out": 0,
    }
    try:
        raw = md_path.read_text(encoding="utf-8", errors="replace")
        result["chars_in"] = len(raw)

        cleaned = clean_text(raw)
        result["chars_out"] = len(cleaned)

        if not cleaned:
            result["status"] = "empty"
            logger.warning("EMPTY after cleaning: %s", md_path)
            return result

        out_path.write_text(cleaned, encoding="utf-8")
        logger.info(
            "OK | %s | %d → %d chars",
            md_path.name, result["chars_in"], result["chars_out"],
        )
    except Exception as exc:
        result["status"] = f"failed: {exc}"
        logger.exception("FAILED | %s", md_path)
    return result


# -----------------------------------------
# MAIN
# -----------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(MARKDOWN_DIR.rglob("*.md"))
    if not files:
        logger.warning("No .md files found under %s", MARKDOWN_DIR)
        return

    logger.info("Found %d .md file(s).", len(files))

    results = [clean_file(f) for f in files]
    ok = sum(1 for r in results if r["status"] == "ok")
    empty = sum(1 for r in results if r["status"] == "empty")
    failed = sum(1 for r in results if r["status"].startswith("failed"))
    logger.info("Done. ok=%d | empty=%d | failed=%d", ok, empty, failed)


if __name__ == "__main__":
    main()
