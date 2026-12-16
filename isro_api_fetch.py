"""
fetch_isro_data.py
Fetches all data from the ISRO community API and stores it locally.
"""

import json
import time
from pathlib import Path
from datetime import datetime, timezone

import requests
import pandas as pd

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
BASE_URL = "https://isro.vercel.app/api"

ENDPOINTS = {
    "spacecrafts":          "spacecrafts",
    "launchers":            "launchers",
    "customer_satellites":  "customer_satellites",
    "centres":              "centres",
    "spacecraft_missions":  "spacecraft_missions",
}

RAW_DIR   = Path("isro_data/raw")
CLEAN_DIR = Path("isro_data/clean")
RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "isro-fetcher/1.0"})


# ----------------------------------------------------------------------
# Fetch helpers
# ----------------------------------------------------------------------
def fetch(endpoint: str, retries: int = 3, backoff: float = 1.5) -> dict:
    """GET an endpoint with retries and exponential backoff."""
    url = f"{BASE_URL}/{endpoint}"
    for attempt in range(1, retries + 1):
        try:
            resp = SESSION.get(url, timeout=15)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            if attempt == retries:
                raise RuntimeError(f"Failed {endpoint} after {retries} tries: {e}")
            time.sleep(backoff ** attempt)


def save_raw(name: str, payload: dict) -> Path:
    """Persist raw JSON exactly as received."""
    path = RAW_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def extract_records(payload: dict) -> list[dict]:
    """
    The API wraps each list under a top-level key (e.g. {"spacecrafts": [...]}).
    This pulls out the first list value it finds, robust to key-name drift.
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for v in payload.values():
            if isinstance(v, list):
                return v
    return []


def save_clean(name: str, records: list[dict]) -> None:
    """Save flattened records as Parquet + CSV."""
    df = pd.DataFrame(records)
    if df.empty:
        print(f"  ! {name}: no records, skipping clean export")
        return

    # Normalise list/dict cells to strings so Parquet doesn't choke
    for col in df.columns:
        if df[col].map(lambda x: isinstance(x, (list, dict))).any():
            df[col] = df[col].map(
                lambda x: json.dumps(x, ensure_ascii=False)
                if isinstance(x, (list, dict)) else x
            )

    df.to_parquet(CLEAN_DIR / f"{name}.parquet", index=False)
    df.to_csv(CLEAN_DIR / f"{name}.csv", index=False)
    print(f"  ✓ {name}: {len(df)} rows, {len(df.columns)} cols")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    summary = []
    timestamp = datetime.now(timezone.utc).isoformat()

    for name, endpoint in ENDPOINTS.items():
        print(f"→ Fetching {endpoint} ...")
        try:
            payload = fetch(endpoint)
        except RuntimeError as e:
            print(f"  ✗ {e}")
            summary.append({"endpoint": endpoint, "status": "failed", "rows": 0})
            continue

        save_raw(name, payload)
        records = extract_records(payload)
        save_clean(name, records)
        summary.append({"endpoint": endpoint, "status": "ok", "rows": len(records)})

    # Write a manifest so downstream jobs know what was fetched and when
    manifest = {
        "fetched_at_utc": timestamp,
        "base_url": BASE_URL,
        "endpoints": summary,
    }
    (Path("isro_data") / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\n=== Summary ===")
    for row in summary:
        print(f"  {row['endpoint']:<22} {row['status']:<6} {row['rows']} rows")


if __name__ == "__main__":
    main()