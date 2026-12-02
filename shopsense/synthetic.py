"""Generate a small fake dataset in the exact Amazon Reviews 2023 format.

Used by the tests and for an offline smoke run. Users have hidden genre
preferences, so collaborative filtering has a real signal to find.
Real results come from the real dataset (python -m shopsense.data).

    python -m shopsense.synthetic --out data/raw
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

GENRES = {
    "racing": ["racing wheel", "drift racer game", "rally championship game", "pedal set"],
    "shooter": ["gaming headset", "tactical shooter game", "pro controller", "aim trainer grips"],
    "rpg": ["fantasy rpg game", "strategy guide", "collector edition rpg", "memory card"],
    "family": ["party game", "kids racing game", "dance mat", "motion controller"],
}
ADJ = ["Wireless", "Premium", "Classic", "Ultra", "Compact", "Deluxe", "Pro", "Lite"]
BRANDS = ["Zentro", "Kavio", "Novex", "Trivo", "Orbix"]
POS = ["Great quality and works perfectly.", "Battery life is excellent, lasts all week.",
       "Very comfortable, my son loves it.", "Sound is clear and the mic is great.",
       "Worth every rupee, fast delivery."]
NEG = ["Stopped working after two weeks.", "Battery drains very fast, disappointed.",
       "Cheap plastic, feels flimsy.", "Mic quality is poor and it disconnects.",
       "Not as described, returning it."]


def generate(out_dir: Path, n_users: int = 300, n_items: int = 120, seed: int = 0,
             category: str = "Synthetic") -> tuple[Path, Path]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    genres = list(GENRES)

    items = []
    for i in range(n_items):
        g = genres[i % len(genres)]
        kind = rng.choice(GENRES[g])
        items.append({
            "parent_asin": f"B{i:09d}",
            "genre": g,
            "title": f"{rng.choice(BRANDS)} {rng.choice(ADJ)} {kind.title()}",
            "price": round(rng.uniform(5, 120), 2) if rng.random() > 0.1 else None,
            "quality": rng.random(),
        })

    meta_path = out_dir / f"meta_{category}.jsonl.gz"
    with gzip.open(meta_path, "wt", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({
                "main_category": "Video Games",
                "title": it["title"],
                "average_rating": round(2.5 + 2.5 * it["quality"], 1),
                "rating_number": rng.randint(5, 5000),
                "features": [f"Great for {it['genre']} fans", "1 year warranty"],
                "description": [f"A {it['genre']} accessory or game."],
                "price": it["price"],
                "store": it["title"].split()[0],
                "categories": ["Video Games", it["genre"].title()],
                "details": {}, "parent_asin": it["parent_asin"],
            }) + "\n")

    review_path = out_dir / f"{category}.jsonl.gz"
    t = 1_600_000_000_000
    with gzip.open(review_path, "wt", encoding="utf-8") as f:
        for u in range(n_users):
            fav = rng.sample(genres, 2)
            pool = [it for it in items if it["genre"] in fav]
            others = [it for it in items if it["genre"] not in fav]
            n = rng.randint(5, 14)
            chosen = rng.sample(pool, min(n, len(pool)))
            if rng.random() < 0.3:
                chosen.append(rng.choice(others))
            for it in chosen:
                t += rng.randint(1_000_000, 50_000_000)
                good = rng.random() < 0.35 + 0.6 * it["quality"]
                rating = rng.choice([4, 5]) if good else rng.choice([1, 2, 3])
                f.write(json.dumps({
                    "rating": float(rating),
                    "title": "Love it" if good else "Not happy",
                    "text": rng.choice(POS if good else NEG),
                    "images": [], "asin": it["parent_asin"], "parent_asin": it["parent_asin"],
                    "user_id": f"U{u:05d}", "timestamp": t,
                    "helpful_vote": rng.randint(0, 20), "verified_purchase": rng.random() < 0.9,
                }) + "\n")
    return review_path, meta_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    p.add_argument("--users", type=int, default=300)
    p.add_argument("--items", type=int, default=120)
    a = p.parse_args()
    r, m = generate(Path(a.out), a.users, a.items)
    print(f"Wrote {r} and {m}")
