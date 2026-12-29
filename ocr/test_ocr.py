"""Run gemma4:e2b on test_images and print corpus CER and WER."""

import json
import re
import socket
import sys
from pathlib import Path

from vlm_engine import extract_markdown

IMAGE_DIR = Path(__file__).resolve().parent / "test_images"
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "gemma4_e2b"
MODEL = "gemma4:e2b"


def distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, item in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (item != other)))
        previous = current
    return previous[-1]


assert distance("abc", "adc") == 1

images = sorted(path for path in IMAGE_DIR.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
char_errors = char_count = word_errors = word_count = 0
failed = 0

for image in images:
    label_path = image.with_suffix(".json")
    try:
        labels = json.loads(label_path.read_text(encoding="utf-8"))
        labels.sort(key=lambda word: (word["line_idx"], word["polygon"]["x0"]))
        lines = {}
        for word in labels:
            lines.setdefault(word["line_idx"], []).append(word["text"])
        reference = "\n".join(" ".join(lines[line]) for line in sorted(lines))

        prediction = extract_markdown(image, MODEL)
        (OUTPUT_DIR / f"{image.stem}.md").write_text(prediction + "\n", encoding="utf-8")
        reference = re.sub(r"\s+", " ", reference).strip()
        prediction = re.sub(r"\s+", " ", prediction).strip()
        reference_words = reference.split()
        prediction_words = prediction.split()
        char_errors += distance(reference, prediction)
        char_count += len(reference)
        word_errors += distance(reference_words, prediction_words)
        word_count += len(reference_words)
        print(f"Processed {image.name}", flush=True)
    except (OSError, RuntimeError, socket.timeout, TimeoutError, ValueError, KeyError) as error:
        failed += 1
        print(f"Failed {image.name}: {error}", flush=True)

print(f"\nModel: {MODEL}")
print(f"Images scored: {len(images) - failed}/{len(images)}")
print(f"CER: {char_errors / char_count:.4%}" if char_count else "CER: N/A")
print(f"WER: {word_errors / word_count:.4%}" if word_count else "WER: N/A")
print(f"Markdown files: {OUTPUT_DIR}")
sys.exit(1 if failed else 0)
