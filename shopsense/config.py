"""Paths and settings shared by every module. Override with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("SHOPSENSE_HOME", ".")).resolve()
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Amazon Reviews 2023 (McAuley Lab) on Hugging Face (uncompressed .jsonl)
REVIEW_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/{category}.jsonl"
META_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_{category}.jsonl"

DEFAULT_CATEGORY = os.getenv("SHOPSENSE_CATEGORY", "Video_Games")

# Text kept per review: enough for sentiment and RAG, small enough for memory
MAX_REVIEW_CHARS = 400
MAX_REVIEWS_PER_ITEM = 30


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
