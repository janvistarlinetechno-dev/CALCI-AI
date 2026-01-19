import json
import logging
from pathlib import Path

# Resolve project root (CALCI-AI)
BASE_DIR = Path(__file__).resolve().parents[2]

# Correct path: scraper/json_exports/urls.json
JSON_PATH = BASE_DIR / "scraper" / "json_exports" / "urls.json"

def load_targets_from_json():
    logging.info(f"🔍 Looking for urls.json at: {JSON_PATH}")

    if not JSON_PATH.exists():
        logging.error("❌ urls.json not found")
        return []

    try:
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            logging.error("❌ urls.json must be a list")
            return []

        logging.info(f"✅ Loaded {len(data)} targets from urls.json")
        return data

    except Exception as e:
        logging.exception("❌ Failed to load urls.json")
        return []
