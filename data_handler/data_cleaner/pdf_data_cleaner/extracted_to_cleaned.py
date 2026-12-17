"""Copy extracted PDF text files into the cleaned PDF text directory."""

import logging
import shutil
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = PROJECT_ROOT / "data" / "extracted" / "pdf_data" / "pdf_text"
DESTINATION_DIR = PROJECT_ROOT / "data" / "cleaned" / "pdf_text"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def copy_text_file(source: Path, destination: Path) -> None:
    """Atomically copy one text file and preserve its file metadata."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        shutil.copy2(source, temporary_path)
        temporary_path.replace(destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def transfer_text_files() -> tuple[int, int]:
    """Copy all .txt files recursively, preserving paths relative to source."""
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {SOURCE_DIR}")

    source_root = SOURCE_DIR.resolve()
    destination_root = DESTINATION_DIR.resolve()
    if (
        destination_root == source_root
        or source_root in destination_root.parents
        or destination_root in source_root.parents
    ):
        raise ValueError("Source and destination directories must not overlap")

    text_files = sorted(
        path for path in SOURCE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".txt"
    )
    if not text_files:
        logger.warning("No .txt files found under %s", SOURCE_DIR)
        return 0, 0

    copied = 0
    failed = 0
    for source in text_files:
        relative_path = source.relative_to(SOURCE_DIR)
        destination = DESTINATION_DIR / relative_path
        try:
            copy_text_file(source, destination)
            copied += 1
            logger.info("Copied %s", relative_path)
        except OSError:
            failed += 1
            logger.exception("Could not copy %s to %s", source, destination)

    logger.info(
        "Transfer complete: copied=%d, failed=%d, destination=%s",
        copied,
        failed,
        DESTINATION_DIR,
    )
    return copied, failed


def main() -> int:
    try:
        _, failed = transfer_text_files()
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Transfer stopped: %s", exc)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
