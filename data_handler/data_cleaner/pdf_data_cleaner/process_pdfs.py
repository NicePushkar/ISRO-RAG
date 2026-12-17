"""Extract text and embedded images from the important ISRO PDF collection."""

import logging
from pathlib import Path

import fitz  # PyMuPDF

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

BASE_DIR = Path("data")
PDF_DIR = BASE_DIR / "raw" / "pdfs" / "isro_imp_docs"
TEXT_DIR = BASE_DIR / "extracted" / "pdf_text"
IMAGES_DIR = BASE_DIR / "extracted" / "pdf_images"

# Skip tiny images (icons, bullets, tracking pixels)
MIN_IMAGE_DIMENSION = 50

# Formats that most browsers can't display → convert to PNG
EXOTIC_IMAGE_EXTS = {"jpx", "jp2", "jbig2", "jb2"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# -----------------------------------------
# HELPERS
# -----------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_text(document: fitz.Document) -> str:
    """Concatenate text of all pages with page markers."""
    chunks: list[str] = []
    for page_num, page in enumerate(document, start=1):
        text = page.get_text("text")
        if text.strip():
            chunks.append(f"\n--- Page {page_num} ---\n{text}")
    return "\n".join(chunks).strip()


def save_image(
    document: fitz.Document,
    xref: int,
    page_num: int,
    img_index: int,
    images_out: Path,
) -> bool:
    """Save one embedded image. Returns True on success."""
    try:
        base = document.extract_image(xref)
    except Exception as exc:
        logger.warning(
            "Page %d: cannot extract xref %d: %s", page_num, xref, exc
        )
        return False

    if not base or not base.get("image"):
        return False

    width = base.get("width", 0)
    height = base.get("height", 0)
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        return False

    ext = (base.get("ext") or "png").lower()
    stem = f"page_{page_num:03d}_img_{img_index:03d}"

    # Convert exotic formats to PNG (built-in, no Pillow needed)
    if ext in EXOTIC_IMAGE_EXTS:
        try:
            pix = fitz.Pixmap(document, xref)
            if pix.n - pix.alpha >= 4:  # CMYK / multi-channel → RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            pix.save(str(images_out / f"{stem}.png"))
            return True
        except Exception as exc:
            logger.warning(
                "Page %d: cannot convert xref %d, saving raw: %s",
                page_num, xref, exc,
            )

    (images_out / f"{stem}.{ext}").write_bytes(base["image"])
    return True


def extract_images(document: fitz.Document, images_out: Path) -> int:
    """Extract all embedded images; deduplicate shared xrefs across pages."""
    saved = 0
    seen_xrefs: set[int] = set()

    for page_num, page in enumerate(document, start=1):
        for img_index, img in enumerate(page.get_images(full=True), start=1):
            xref = img[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            if save_image(document, xref, page_num, img_index, images_out):
                saved += 1

    return saved


# -----------------------------------------
# PER-PDF EXTRACTION
# -----------------------------------------

def extract_pdf(pdf_path: Path) -> dict:
    relative_path = pdf_path.relative_to(PDF_DIR)

    text_out = (TEXT_DIR / relative_path).with_suffix(".txt")
    images_out = IMAGES_DIR / relative_path.with_suffix("")

    ensure_dir(text_out.parent)
    ensure_dir(images_out)

    result = {
        "pdf": str(pdf_path),
        "text_saved": False,
        "text_chars": 0,
        "images_saved": 0,
        "status": "ok",
    }

    try:
        with fitz.open(pdf_path) as document:
            text = extract_text(document)
            if text:
                text_out.write_text(text, encoding="utf-8")
                result["text_saved"] = True
                result["text_chars"] = len(text)
            else:
                logger.warning(
                    "NO TEXT (OCR required later): %s", pdf_path
                )

            result["images_saved"] = extract_images(
                document, images_out
            )

        logger.info(
            "OK | %s | text=%d chars | images=%d",
            pdf_path.name,
            result["text_chars"],
            result["images_saved"],
        )

    except Exception as exc:
        result["status"] = f"failed: {exc}"
        logger.exception("FAILED | %s", pdf_path)

    return result


# -----------------------------------------
# MAIN
# -----------------------------------------

def main() -> None:
    ensure_dir(TEXT_DIR)
    ensure_dir(IMAGES_DIR)

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found under %s", PDF_DIR)
        return

    logger.info("Found %d PDF(s).", len(pdf_files))

    results = [extract_pdf(p) for p in pdf_files]

    ok = sum(1 for r in results if r["status"] == "ok")
    failed = sum(1 for r in results if r["status"] != "ok")
    no_text = sum(1 for r in results if not r["text_saved"])

    logger.info(
        "Done. ok=%d | no_text=%d | failed=%d", ok, no_text, failed
    )


if __name__ == "__main__":
    main()
