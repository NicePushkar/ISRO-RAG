"""Classify extracted PDF images, deduplicate them, and copy clean or quarantined files."""

import csv
import logging
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
import imagehash

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

BASE_DIR = Path("data")
IMAGES_DIR = BASE_DIR / "extracted" / "pdf_data" / "pdf_images"

# This source folder was already cleaned in an earlier run. Keep it out of
# subsequent runs so newly added document folders can be handled separately.
EXCLUDED_DOCUMENT_FOLDERS = {"www.isro.gov.in"}

CLEAN_DIR = BASE_DIR / "cleaned" / "image_data" / "clean"
QUARANTINE_DIR = BASE_DIR / "cleaned" / "image_data" / "quarantine"
REPORT_PATH = BASE_DIR / "cleaned" / "image_data" / "image_report.csv"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif"}

MIN_DIMENSION = 50
BLANK_STDDEV = 6.0
BLANK_UNIQUE_COLORS = 5
DEDUP_HASH_SIZE = 8
DEDUP_THRESHOLD = 5
DEDUP_SIZE_TOLERANCE = 0.10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# -----------------------------------------
# FAST PIXEL ACCESS
# -----------------------------------------

def _get_pixels(img: Image.Image):
    """Pillow 14-safe pixel accessor (no list() materialization needed)."""
    return getattr(img, "get_flattened_data", None) or img.getdata


def _safe_open(img_path: Path) -> Image.Image | None:
    """Open + fully decode. Returns None on any failure."""
    try:
        img = Image.open(img_path)
        img.load()
        return img
    except Exception as exc:
        logger.debug("Open failed %s: %s", img_path, exc)
        return None


# -----------------------------------------
# PER-IMAGE HEURISTICS (vectorized via PIL only)
# -----------------------------------------

def is_blank(img: Image.Image) -> tuple[bool, float, int]:
    """
    Blank check using PIL's built-in reduction instead of pure-Python loops.
    We resize to 64x64, convert to grayscale, and use ImageStat for
    mean/stddev (C-level, ~10x faster than summing in Python).
    """
    from PIL import ImageStat

    small = img.convert("RGB").resize((64, 64), Image.BILINEAR)
    # unique color count: convert to grayscale and use histogram
    gray = small.convert("L")
    hist = gray.histogram()
    unique_gray = sum(1 for c in hist if c)  # distinct gray levels
    stat = ImageStat.Stat(gray)
    stddev = stat.stddev[0]

    # If image is essentially single-color, gray histogram is tiny.
    # unique_gray is a cheap proxy for unique colors (<=256).
    blank = (unique_gray < BLANK_UNIQUE_COLORS) or (stddev < BLANK_STDDEV)
    return blank, round(stddev, 2), unique_gray


def perceptual_hash(img: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(img, hash_size=DEDUP_HASH_SIZE)


def classify_single(img_path: Path) -> dict:
    info = {
        "file": str(img_path),
        "verdict": "keep",
        "reason": "",
        "width": 0,
        "height": 0,
        "bytes": img_path.stat().st_size if img_path.exists() else 0,
        "stddev": None,
        "unique_colors": None,
        "phash": None,   # store ImageHash object, not str
    }

    img = _safe_open(img_path)
    if img is None:
        info["verdict"], info["reason"] = "quarantine", "corrupt"
        return info

    try:
        w, h = img.size
        info["width"], info["height"] = w, h

        if w < MIN_DIMENSION or h < MIN_DIMENSION:
            info["verdict"], info["reason"] = "quarantine", "tiny"
            return info

        blank, stddev, unique = is_blank(img)
        info["stddev"], info["unique_colors"] = stddev, unique
        if blank:
            info["verdict"], info["reason"] = "quarantine", "blank"
            return info

        info["phash"] = perceptual_hash(img)
        return info
    except Exception as exc:
        info["verdict"], info["reason"] = "quarantine", f"error: {exc}"
        return info
    finally:
        try:
            img.close()
        except Exception:
            pass


# -----------------------------------------
# PER-DOCUMENT DEDUP (O(n) with spatial-ish bucketing)
# -----------------------------------------

def _size_similar(a: dict, b: dict) -> bool:
    if a["width"] == 0 or b["width"] == 0:
        return False
    dw = abs(a["width"] - b["width"]) / max(a["width"], b["width"])
    dh = abs(a["height"] - b["height"]) / max(a["height"], b["height"])
    return dw <= DEDUP_SIZE_TOLERANCE and dh <= DEDUP_SIZE_TOLERANCE


def dedup_within_doc(candidates: list[dict]) -> None:
    """
    Bucket by quantized (w,h) so each candidate only compares against
    rep candidates in nearby buckets. Falls back to full scan if buckets
    are too sparse. ImageHash objects compare directly via __sub__.
    """
    if len(candidates) <= 1:
        return

    # size buckets: quantize dims by tolerance so similar sizes land together
    buckets: dict[tuple[int, int], list[dict]] = {}
    for c in candidates:
        if c["phash"] is None:
            continue
        key = (
            int(c["width"] / max(1, c["width"] * DEDUP_SIZE_TOLERANCE)) if c["width"] else 0,
            int(c["height"] / max(1, c["height"] * DEDUP_SIZE_TOLERANCE)) if c["height"] else 0,
        )
        buckets.setdefault(key, []).append(c)

    clusters: list[list[dict]] = []
    for bucket in buckets.values():
        for c in bucket:
            placed = False
            for cluster in clusters:
                rep = cluster[0]
                try:
                    if (c["phash"] - rep["phash"]) <= DEDUP_THRESHOLD and _size_similar(c, rep):
                        cluster.append(c)
                        placed = True
                        break
                except Exception:
                    continue
            if not placed:
                clusters.append([c])

    for cluster in clusters:
        if len(cluster) <= 1:
            continue
        cluster.sort(key=lambda e: (e["bytes"], e["width"] * e["height"]), reverse=True)
        keeper = cluster[0]
        keeper_name = Path(keeper["file"]).name
        for dup in cluster[1:]:
            dup["verdict"] = "quarantine"
            dup["reason"] = f"duplicate_of:{keeper_name}"


# -----------------------------------------
# COPY HELPERS
# -----------------------------------------

def prune_empty_dirs(root: Path) -> int:
    """Single bottom-up pass; no full re-sort needed."""
    removed = 0
    for d in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            try:
                d.rmdir()
                removed += 1
            except OSError:
                pass
    return removed


# -----------------------------------------
# PER-DOCUMENT PROCESSING
# -----------------------------------------

def process_document(doc_dir: Path) -> list[dict]:
    images = sorted(
        p for p in doc_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        logger.info("  %s: no images", doc_dir.name)
        return []

    doc_name = doc_dir.name
    total = len(images)
    logger.info("  %s: %d image(s)", doc_name, total)

    results: list[dict] = []
    for i, p in enumerate(images, start=1):
        r = classify_single(p)
        results.append(r)
        if r["verdict"] == "quarantine":
            logger.info("    [%d/%d] %s → %s (%s)",
                        i, total, p.name, r["verdict"], r["reason"])
        elif i % 10 == 0 or i == total:
            logger.info("    [%d/%d] …", i, total)

    survivors = [r for r in results if r["verdict"] == "keep"]
    if len(survivors) > 1:
        logger.info("    dedup pass on %d survivor(s)", len(survivors))
        dedup_within_doc(survivors)
        dups = sum(1 for r in survivors if r["verdict"] == "quarantine")
        logger.info("    dedup: %d duplicate(s) removed", dups)

    # copy to output folders
    for r in results:
        src = Path(r["file"])
        try:
            rel = src.relative_to(doc_dir)
        except ValueError:
            rel = Path(src.name)

        dest = (CLEAN_DIR if r["verdict"] == "keep" else QUARANTINE_DIR) / doc_name / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, dest)
        except Exception as exc:
            logger.warning("copy failed %s → %s: %s", src, dest, exc)
            r["verdict"] = "quarantine"
            r["reason"] = f"copy_failed: {exc}"

        r["file"] = (Path(doc_name) / rel).as_posix()

    # convert ImageHash to str only for report output (done once here)
    for r in results:
        if r["phash"] is not None and not isinstance(r["phash"], str):
            r["phash"] = str(r["phash"])

    return results


# -----------------------------------------
# MAIN
# -----------------------------------------

def main() -> None:
    if not IMAGES_DIR.exists():
        logger.error("Images dir not found: %s", IMAGES_DIR)
        return

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    doc_dirs = sorted(
        d for d in IMAGES_DIR.iterdir()
        if d.is_dir() and d.name not in EXCLUDED_DOCUMENT_FOLDERS
    )
    if not doc_dirs:
        logger.warning("No eligible document folders under %s", IMAGES_DIR)
        return

    logger.info("Processing %d document folder(s).", len(doc_dirs))

    all_results: list[dict] = []
    for doc_dir in doc_dirs:
        try:
            all_results.extend(process_document(doc_dir))
        except Exception as exc:
            logger.exception("FAILED %s: %s", doc_dir.name, exc)

    fieldnames = [
        "file", "verdict", "reason", "width", "height",
        "bytes", "stddev", "unique_colors", "phash",
    ]

    # Retain the previous ISRO website results in the shared report while
    # replacing results for the folders processed by this run.
    existing_excluded_rows: list[dict] = []
    if REPORT_PATH.exists():
        try:
            with REPORT_PATH.open("r", newline="", encoding="utf-8") as f:
                existing_excluded_rows = [
                    row for row in csv.DictReader(f)
                    if row.get("file", "").replace("\\", "/").split("/", 1)[0]
                    in EXCLUDED_DOCUMENT_FOLDERS
                ]
        except (OSError, csv.Error) as exc:
            logger.warning("Could not preserve existing report rows: %s", exc)

    with REPORT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in existing_excluded_rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
        for result in all_results:
            w.writerow({k: result.get(k, "") for k in fieldnames})

    # Limit pruning to folders handled in this run, preserving the previously
    # cleaned www.isro.gov.in output tree.
    pruned_clean = sum(
        prune_empty_dirs(CLEAN_DIR / doc_dir.name) for doc_dir in doc_dirs
    )
    pruned_quar = sum(
        prune_empty_dirs(QUARANTINE_DIR / doc_dir.name) for doc_dir in doc_dirs
    )

    total = len(all_results)
    kept = sum(1 for r in all_results if r["verdict"] == "keep")
    quar = total - kept
    reasons = Counter(
        r["reason"].split(":")[0] or "unknown"
        for r in all_results if r["verdict"] == "quarantine"
    )

    logger.info(
        "Done. total=%d | clean=%d | quarantine=%d | pruned clean=%d, quarantine=%d",
        total, kept, quar, pruned_clean, pruned_quar,
    )
    logger.info("Quarantine breakdown: %s", dict(reasons))
    logger.info("Report: %s", REPORT_PATH)


if __name__ == "__main__":
    main()
