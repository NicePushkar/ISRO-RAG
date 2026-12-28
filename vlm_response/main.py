"""Extract Markdown from images in test_images using local Ollama."""

import argparse
from pathlib import Path
import socket
import sys

from vlm_engine import extract_markdown

PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = PROJECT_DIR / "test_images"
OUTPUT_DIR = PROJECT_DIR / "output"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract image contents to Markdown with local Ollama.")
    parser.add_argument("--force", action="store_true", help="overwrite existing Markdown files")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ) if IMAGE_DIR.is_dir() else []

    if not images:
        print(f"No supported images found in {IMAGE_DIR}")
        return 0

    succeeded = failed = skipped = 0
    for image_path in images:
        output_path = OUTPUT_DIR / f"{image_path.stem}.md"
        if output_path.exists() and not args.force:
            print(f"[SKIP] {image_path.name}: output already exists")
            skipped += 1
            continue

        print(f"[PROCESSING] {image_path.name}", flush=True)
        try:
            markdown = extract_markdown(image_path)
            output_path.write_text(markdown + "\n", encoding="utf-8")
        except (OSError, RuntimeError, socket.timeout, TimeoutError, ValueError) as error:
            print(f"[FAILED] {image_path.name}: {error}")
            failed += 1
        else:
            print(f"[DONE] {image_path.name} -> {output_path}")
            succeeded += 1

    print(f"Finished: {succeeded} processed, {skipped} skipped, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
