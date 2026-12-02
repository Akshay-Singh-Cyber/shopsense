"""Offline evaluation of the recommenders, done the way a production team would.

Protocol
  * validation: fit on train, rank all products, score each user's next (validation) item
  * hybrid weights are tuned on validation only
  * test: refit on train + validation, score each user's final (test) item
  * already-seen items are never recommended; ranking is over the full catalogue
Reports Recall/NDCG/MRR@10, coverage, novelty, lift over popularity, and results by
user activity (cold vs heavy users).
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics
from .recommenders import (ContentBased, Hybrid, ItemKNN, Popularity, PureSVD, RecData,
                           recommend)

K = 10
WEIGHT_GRID = {
    "item_knn": [0.0, 0.5, 1.0],
    "pure_svd": [0.0, 0.5, 1.0],
    "content": [0.0, 0.25, 0.5],
    "popularity": [0.0, 0.1],
}


def base_models(factors: int = 64, neighbors: int = 100) -> dict:
    return {"popularity": Popularity(), "item_knn": ItemKNN(neighbors=neighbors),
            "pure_svd": PureSVD(factors=factors), "content": ContentBased()}


def _targets(heldout: pd.DataFrame, data: RecData, max_users: int | None, seed: int):
    h = heldout[heldout.user_id.isin(data.user2idx) & heldout.item_id.isin(data.item2idx)]
    if max_users and len(h) > max_users:
        h = h.sample(max_users, random_state=seed)
    users = h.user_id.map(data.user2idx).to_numpy()
    targets = h.item_id.map(data.item2idx).to_numpy()
    return users, targets


def tune_hybrid(models: dict, data: RecData, users: np.ndarray, targets: np.ndarray,
                batch: int = 512) -> tuple[dict, float]:
    """Grid-search blend weights on validation NDCG@10 (scores computed once per batch)."""
    combos = [dict(zip(WEIGHT_GRID, w)) for w in itertools.product(*WEIGHT_GRID.values())]
    combos = [c for c in combos if sum(c.values()) > 0]
    ndcg_sum = np.zeros(len(combos))
    for start in range(0, len(users), batch):
        u, t = users[start:start + batch], targets[start:start + batch]
        norm = {}
        for name, m in models.items():
            s = m.score(u, data).astype(np.float32)
            norm[name] = s / (np.abs(s).max(axis=1, keepdims=True) + 1e-9)
        seen = data.X[u].nonzero()
        for ci, c in enumerate(combos):
            s = sum(w * norm[n] for n, w in c.items() if w)
            s[seen] = -np.inf
            top = np.argpartition(-s, K, axis=1)[:, :K]
            order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1)
            recs = np.take_along_axis(top, order, axis=1)
            ndcg_sum[ci] += metrics.ranking_metrics(recs, t, K)[f"ndcg@{K}"] * len(u)
    best = int(np.argmax(ndcg_sum))
    return combos[best], float(ndcg_sum[best] / len(users))


def _evaluate(models: dict, data: RecData, users, targets, history_len) -> tuple[dict, dict]:
    pop = np.asarray(data.X.sum(axis=0)).ravel()
    rows, segments = {}, {}
    buckets = pd.cut(history_len, [0, 4, 9, 19, np.inf], labels=["<=4", "5-9", "10-19", "20+"])
    for name, m in models.items():
        t0 = time.time()
        recs = recommend(m, data, users, K)
        r = metrics.ranking_metrics(recs, targets, K)
        r["coverage"] = metrics.coverage(recs, data.X.shape[1])
        r["novelty"] = metrics.novelty(recs, pop, data.X.shape[0])
        r["seconds"] = round(time.time() - t0, 2)
        rows[name] = r
        hits = metrics.per_user_hits(recs, targets, K)
        segments[name] = pd.Series(hits).groupby(buckets, observed=False).mean().round(4).to_dict()
    base = rows["popularity"][f"ndcg@{K}"]
    for r in rows.values():
        r["ndcg_lift_vs_popularity"] = round((r[f"ndcg@{K}"] / base - 1) * 100, 1) if base else None
    return rows, segments


def run(processed: dict[str, pd.DataFrame], reports_dir: Path, max_users: int | None = 20000,
        tune_users: int = 5000, seed: int = 42, factors: int = 64, neighbors: int = 100) -> dict:
    items = processed["items"]
    train, valid, test = processed["train"], processed["valid"], processed["test"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ---------- validation: fit on train, tune the hybrid
    print("Validation phase: fitting on train")
    data_v = RecData.build(train, items)
    models_v = {n: m.fit(data_v) for n, m in base_models(factors, neighbors).items()}
    vu, vt = _targets(valid, data_v, tune_users, seed)
    weights, val_ndcg = tune_hybrid(models_v, data_v, vu, vt)
    print(f"  best hybrid weights {weights}  (validation NDCG@{K} = {val_ndcg:.4f})")

    # ---------- test: refit on train + valid
    print("Test phase: refitting on train + validation")
    trval = pd.concat([train, valid], ignore_index=True)
    data_t = RecData.build(trval, items)
    models_t = {n: m.fit(data_t) for n, m in base_models(factors, neighbors).items()}
    for m in models_t.values():
        m._fitted = True
    models_t["hybrid"] = Hybrid(dict(models_t), weights).fit(data_t)
    tu, tt = _targets(test, data_t, max_users, seed)
    history = np.asarray(data_t.X[tu].sum(axis=1)).ravel()
    results, segments = _evaluate(models_t, data_t, tu, tt, history)

    table = pd.DataFrame(results).T[[f"recall@{K}", f"ndcg@{K}", f"mrr@{K}", "coverage",
                                     "novelty", "ndcg_lift_vs_popularity", "seconds"]]
    table = table.sort_values(f"ndcg@{K}", ascending=False)
    print(table.round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table[f"recall@{K}"], 0.4, label=f"Recall@{K}", color="#3b6ea8")
    ax.bar(x + 0.2, table[f"ndcg@{K}"], 0.4, label=f"NDCG@{K}", color="#e8a33d")
    ax.set_xticks(x, table.index, rotation=15)
    ax.set_title(f"Recommenders on held-out test interactions ({len(tu):,} users)")
    ax.legend(); fig.tight_layout()
    fig.savefig(reports_dir / "recsys_results.png", dpi=150); plt.close(fig)

    seg = pd.DataFrame(segments).T
    summary = {"k": K, "eval_users": int(len(tu)), "n_items": int(data_t.X.shape[1]),
               "hybrid_weights": weights, "validation_ndcg_hybrid": round(val_ndcg, 4),
               "results": {n: {k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in r.items()} for n, r in results.items()},
               "recall_by_user_history": seg.to_dict(orient="index")}
    (reports_dir / "recsys_results.json").write_text(json.dumps(summary, indent=2, default=str))
    md = ["# Recommender evaluation", "",
          f"Leave-last-out on {len(tu):,} test users, full-catalogue ranking over "
          f"{data_t.X.shape[1]:,} products, seen items excluded.", "",
          table.round(4).to_markdown() if _tab() else table.round(4).to_string(), "",
          f"Hybrid weights (tuned on validation): `{weights}`", "",
          f"## Recall@{K} by user history length (cold vs heavy users)", "",
          seg.to_markdown() if _tab() else seg.to_string(), "",
          "![results](recsys_results.png)"]
    (reports_dir / "recsys_results.md").write_text("\n".join(md))
    return summary


def _tab() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
