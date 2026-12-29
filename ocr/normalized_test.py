"""Score existing OCR Markdown against JSON labels without running a model."""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABEL_DIR = ROOT / "test_images"
PREDICTION_DIR = ROOT / "output" / "gemma4_e2b"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PLACEHOLDER = re.compile(r"%[^%]+%")
MODEL_NOTES = re.compile(r"(?im)^\s*\[(?:diagram|right side) structure\]\s*$")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = MODEL_NOTES.sub(" ", text)
    text = re.sub(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+|#{1,6}\s+)", "", text)
    text = re.sub(r"(?m)^\s*[①-⑳]\s*(?:[-.)]\s*)?", "", text)
    text = re.sub(r"[`*_~|]", " ", text)
    text = "".join("" if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.split())


def edit_distance(reference, prediction) -> int:
    previous = list(range(len(prediction) + 1))
    for row, item in enumerate(reference, 1):
        current = [row]
        for column, other in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (item != other)))
        previous = current
    return previous[-1]


assert edit_distance("abc", "adc") == 1

images = sorted(path for path in LABEL_DIR.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                and path.with_suffix(".json").exists())
char_errors = char_count = word_errors = word_count = word_matches = 0
scored = 0

for image in images:
    label_path = image.with_suffix(".json")
    prediction_path = PREDICTION_DIR / f"{image.stem}.md"
    if not prediction_path.exists():
        print(f"Skipped {image.name}: missing {prediction_path.name}")
        continue

    labels = json.loads(label_path.read_text(encoding="utf-8"))
    labels = [word for word in labels if not PLACEHOLDER.fullmatch(word["text"].strip())]
    labels.sort(key=lambda word: (word["line_idx"], word["polygon"]["x0"]))
    reference = normalize(" ".join(word["text"] for word in labels))
    prediction = normalize(prediction_path.read_text(encoding="utf-8"))
    reference_words, prediction_words = reference.split(), prediction.split()

    char_errors += edit_distance(reference, prediction)
    char_count += len(reference)
    word_errors += edit_distance(reference_words, prediction_words)
    word_count += len(reference_words)
    word_matches += sum((Counter(reference_words) & Counter(prediction_words)).values())
    scored += 1

if not char_count or not word_count:
    print("No matching JSON and Markdown files found.")
    sys.exit(1)

print(f"Files scored: {scored}/{len(images)}")
print(f"Normalized CER: {char_errors / char_count:.4%} ({char_errors}/{char_count} character errors)")
print(f"Normalized WER: {word_errors / word_count:.4%} ({word_errors}/{word_count} word errors)")
print(f"Order-free word recall: {word_matches / word_count:.4%} ({word_matches}/{word_count} reference words found)")
