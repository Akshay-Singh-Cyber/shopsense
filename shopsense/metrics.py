"""Ranking metrics for leave-one-out evaluation (one held-out item per user).

HitRate@k / Recall@k : did the held-out item appear in the top k?
NDCG@k               : like HitRate, but rewards ranking it higher (1 / log2(rank + 2))
MRR@k                : 1 / rank of the held-out item (0 if not in top k)
Coverage             : share of the catalogue that gets recommended to anyone
Novelty              : average -log2(popularity) of recommended items (higher = less obvious)
"""

from __future__ import annotations

import numpy as np


def ranking_metrics(recs: np.ndarray, targets: np.ndarray, k: int) -> dict[str, float]:
    recs = recs[:, :k]
    hits = recs == targets[:, None]
    hit_any = hits.any(axis=1)
    rank = hits.argmax(axis=1)                       # 0-based position (0 if no hit; masked below)
    ndcg = np.where(hit_any, 1.0 / np.log2(rank + 2), 0.0)
    mrr = np.where(hit_any, 1.0 / (rank + 1), 0.0)
    return {f"recall@{k}": float(hit_any.mean()),
            f"ndcg@{k}": float(ndcg.mean()),
            f"mrr@{k}": float(mrr.mean())}


def coverage(recs: np.ndarray, n_items: int) -> float:
    return float(len(np.unique(recs)) / n_items)


def novelty(recs: np.ndarray, item_popularity: np.ndarray, n_users: int) -> float:
    p = np.clip(item_popularity[recs] / max(n_users, 1), 1e-9, 1.0)
    return float((-np.log2(p)).mean())


def per_user_hits(recs: np.ndarray, targets: np.ndarray, k: int) -> np.ndarray:
    return (recs[:, :k] == targets[:, None]).any(axis=1)
