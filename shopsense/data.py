"""Download and prepare Amazon Reviews 2023 data for recommendation, NLP and search.

Pipeline:
  1. download the review and metadata files for one category
  2. pass 1: read only (user, item, rating, time) -> memory-light interaction table
  3. k-core filter: keep users and items with at least k interactions
  4. pass 2: read review text only for kept interactions (capped per item)
  5. read product metadata for kept items
  6. leave-last-out split per user: last interaction -> test, second last -> validation

Usage:
    python -m shopsense.data --category Video_Games
    python -m shopsense.data --category All_Beauty --k 3        # small, quick
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import requests

from . import config


# ---------------------------------------------------------------- download

def download(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    """Stream a file to disk. Skips the download if the file already exists."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already downloaded: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk_size=chunk):
                f.write(block)
                done += len(block)
                if total:
                    print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="")
    print()
    tmp.rename(dest)
    return dest


def raw_paths(category: str, raw_dir: Path = config.RAW_DIR) -> tuple[Path, Path]:
    return raw_dir / f"{category}.jsonl", raw_dir / f"meta_{category}.jsonl"


def iter_jsonl(path: Path) -> Iterator[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------- loading

def load_interactions(review_path: Path) -> pd.DataFrame:
    """Pass 1: only the four columns recommendation needs."""
    users, items, ratings, times = [], [], [], []
    for r in iter_jsonl(review_path):
        users.append(r["user_id"])
        items.append(r.get("parent_asin") or r["asin"])
        ratings.append(float(r.get("rating", 0)))
        times.append(int(r.get("timestamp", 0)))
    df = pd.DataFrame({"user_id": users, "item_id": items,
                       "rating": np.array(ratings, dtype=np.float32),
                       "ts": np.array(times, dtype=np.int64)})
    # a user reviewing the same product twice counts once (keep the first)
    df = df.sort_values("ts").drop_duplicates(["user_id", "item_id"], keep="first")
    return df.reset_index(drop=True)


def k_core(df: pd.DataFrame, k_user: int = 5, k_item: int = 5) -> pd.DataFrame:
    """Repeatedly drop users and items with fewer than k interactions until stable."""
    while True:
        n = len(df)
        ic = df["item_id"].map(df["item_id"].value_counts())
        df = df[ic >= k_item]
        uc = df["user_id"].map(df["user_id"].value_counts())
        df = df[uc >= k_user]
        if len(df) == n:
            return df.reset_index(drop=True)


def load_reviews(review_path: Path, keep: pd.DataFrame,
                 max_chars: int = config.MAX_REVIEW_CHARS,
                 max_per_item: int = config.MAX_REVIEWS_PER_ITEM) -> pd.DataFrame:
    """Pass 2: review text only for kept (user, item) pairs, capped per item."""
    wanted = set(zip(keep["user_id"], keep["item_id"]))
    rows = []
    for r in iter_jsonl(review_path):
        item = r.get("parent_asin") or r["asin"]
        if (r["user_id"], item) not in wanted:
            continue
        text = (r.get("text") or "").replace("<br />", " ").strip()
        rows.append({
            "user_id": r["user_id"], "item_id": item,
            "rating": float(r.get("rating", 0)), "ts": int(r.get("timestamp", 0)),
            "title": (r.get("title") or "")[:120],
            "text": text[:max_chars],
            "helpful_vote": int(r.get("helpful_vote", 0) or 0),
            "verified": bool(r.get("verified_purchase", False)),
        })
    df = pd.DataFrame(rows).drop_duplicates(["user_id", "item_id"])
    # keep the most helpful (then most recent) reviews per item for the RAG index
    df = (df.sort_values(["item_id", "helpful_vote", "ts"], ascending=[True, False, False])
            .groupby("item_id", group_keys=False).head(max_per_item))
    df = df.reset_index(drop=True)
    df.insert(0, "review_id", [f"R{i}" for i in range(len(df))])
    return df


def _parse_price(value) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).replace("$", "").replace(",", "").strip()
    try:
        return float(s.split()[0].split("-")[0])
    except (ValueError, IndexError):
        return math.nan


def _join(value, sep: str = " ") -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return sep.join(str(v) for v in value if v)
    return str(value)


def load_meta(meta_path: Path, item_ids: set[str]) -> pd.DataFrame:
    rows = []
    for m in iter_jsonl(meta_path):
        item = m.get("parent_asin")
        if item not in item_ids:
            continue
        rows.append({
            "item_id": item,
            "title": (m.get("title") or "").strip(),
            "store": (m.get("store") or "").strip(),
            "main_category": m.get("main_category") or "",
            "categories": _join(m.get("categories"), " > "),
            "features": _join(m.get("features"))[:1000],
            "description": _join(m.get("description"))[:1000],
            "price": _parse_price(m.get("price")),
            "average_rating": float(m.get("average_rating") or 0),
            "rating_number": int(m.get("rating_number") or 0),
        })
    return pd.DataFrame(rows).drop_duplicates("item_id").reset_index(drop=True)


# ---------------------------------------------------------------- split

def leave_last_out(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per user, by time: last -> test, second last -> validation, rest -> train.

    A time-based split mimics production: we predict what a user does next from
    their past. A random split would leak future behaviour into training.
    """
    df = df.sort_values(["user_id", "ts"]).copy()
    pos_from_end = df.groupby("user_id").cumcount(ascending=False)
    test = df[pos_from_end == 0]
    valid = df[pos_from_end == 1]
    train = df[pos_from_end >= 2]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------- pipeline

def prepare(review_path: Path, meta_path: Path, out_dir: Path = config.PROCESSED_DIR,
            k: int = 5) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Pass 1: interactions")
    inter = load_interactions(review_path)
    n_raw = len(inter)
    print(f"  {n_raw:,} interactions, {inter.user_id.nunique():,} users, {inter.item_id.nunique():,} items")

    inter = k_core(inter, k, k)
    if inter.empty:
        raise ValueError(f"Nothing left after {k}-core filtering. Try a smaller --k.")
    print(f"  after {k}-core: {len(inter):,} interactions, "
          f"{inter.user_id.nunique():,} users, {inter.item_id.nunique():,} items")

    print("Pass 2: review text")
    reviews = load_reviews(review_path, inter)
    print(f"  {len(reviews):,} reviews kept for NLP/RAG")

    print("Product metadata")
    items = load_meta(meta_path, set(inter.item_id.unique()))
    # items missing metadata still work for collaborative filtering; give them a placeholder
    missing = set(inter.item_id.unique()) - set(items.item_id)
    if missing:
        items = pd.concat([items, pd.DataFrame({"item_id": sorted(missing), "title": "",
                                                "price": math.nan})], ignore_index=True)
        items = items.fillna({"store": "", "main_category": "", "categories": "",
                              "features": "", "description": "", "average_rating": 0.0,
                              "rating_number": 0})
    print(f"  {len(items):,} products ({len(missing):,} without metadata)")

    train, valid, test = leave_last_out(inter)
    for name, frame in [("train", train), ("valid", valid), ("test", test),
                        ("items", items), ("reviews", reviews), ("interactions", inter)]:
        frame.to_pickle(out_dir / f"{name}.pkl")

    stats = {
        "raw_interactions": n_raw,
        "interactions": len(inter),
        "users": int(inter.user_id.nunique()),
        "items": int(inter.item_id.nunique()),
        "density": len(inter) / (inter.user_id.nunique() * inter.item_id.nunique()),
        "train": len(train), "valid": len(valid), "test": len(test),
        "reviews_with_text": len(reviews),
        "items_with_price": int(items["price"].notna().sum()),
        "k_core": k,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Saved to {out_dir}/  ({stats['seconds']}s)")
    return stats


def load_processed(out_dir: Path = config.PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    names = ["train", "valid", "test", "items", "reviews", "interactions"]
    missing = [n for n in names if not (out_dir / f"{n}.pkl").exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {out_dir}. Run: python -m shopsense.data")
    return {n: pd.read_pickle(out_dir / f"{n}.pkl") for n in names}


def main(argv=None):
    p = argparse.ArgumentParser(description="Download and prepare Amazon Reviews 2023 data.")
    p.add_argument("--category", default=config.DEFAULT_CATEGORY,
                   help="e.g. Video_Games, All_Beauty, Appliances, Software")
    p.add_argument("--k", type=int, default=5, help="k-core: min interactions per user and item")
    p.add_argument("--reviews", help="use a local reviews .jsonl(.gz) instead of downloading")
    p.add_argument("--meta", help="use a local metadata .jsonl(.gz) instead of downloading")
    p.add_argument("--out", default=str(config.PROCESSED_DIR))
    args = p.parse_args(argv)

    config.ensure_dirs()
    if args.reviews and args.meta:
        review_path, meta_path = Path(args.reviews), Path(args.meta)
    else:
        review_path, meta_path = raw_paths(args.category)
        download(config.REVIEW_URL.format(category=args.category), review_path)
        download(config.META_URL.format(category=args.category), meta_path)
    stats = prepare(review_path, meta_path, Path(args.out), k=args.k)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
