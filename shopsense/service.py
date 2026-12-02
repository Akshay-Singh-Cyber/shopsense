"""ShopSense service: one object that holds every trained component.

Used by the agent's tools and by the FastAPI app, so both always behave the same.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .nlp import ProductSearch, ReviewIndex, SentimentModel
from .recommenders import ContentBased, Hybrid, ItemKNN, Popularity, PureSVD, RecData, recommend


class ShopSense:
    def __init__(self, items: pd.DataFrame, interactions: pd.DataFrame, reviews: pd.DataFrame,
                 hybrid_weights: dict, sentiment: SentimentModel | None = None,
                 factors: int = 64, neighbors: int = 100):
        self.items = items.reset_index(drop=True)
        self.data = RecData.build(interactions, self.items)
        self.models = {"popularity": Popularity(), "item_knn": ItemKNN(neighbors=neighbors),
                       "pure_svd": PureSVD(factors=factors), "content": ContentBased()}
        for m in self.models.values():
            m.fit(self.data)
            m._fitted = True
        self.models["hybrid"] = Hybrid(dict(self.models), hybrid_weights)
        self.hybrid_weights = hybrid_weights
        self.search_engine = ProductSearch(self.items, use_embeddings=False)
        self.review_index = ReviewIndex(reviews, sentiment)
        self.sentiment = sentiment
        self._idx2item = self.data.idx2item

    # ---------------------------------------------------------------- helpers
    def _card(self, item_idx: int, **extra) -> dict:
        return self.search_engine.card(int(item_idx), **extra)

    def has_product(self, product_id: str) -> bool:
        return product_id in self.data.item2idx

    # ---------------------------------------------------------------- tools
    def recommend_for_user(self, user_id: str, k: int = 5, model: str = "hybrid") -> dict:
        k = max(1, min(int(k), 50))
        if model not in self.models:
            raise ValueError(f"Unknown model '{model}'. Options: {list(self.models)}")
        if user_id not in self.data.user2idx:
            # cold start: a new user has no history, so fall back to popular, well-rated products
            pop = self.models["popularity"].counts
            top = np.argsort(-pop)[:k]
            return {"user_id": user_id, "known_user": False, "model": "popularity (cold start)",
                    "products": [self._card(i) for i in top]}
        u = np.array([self.data.user2idx[user_id]])
        recs = recommend(self.models[model], self.data, u, k)[0]
        history = self.data.X[u[0]].indices
        return {"user_id": user_id, "known_user": True, "model": model,
                "history": [self._card(i) for i in history[-5:]],
                "products": [self._card(i) for i in recs]}

    def similar_products(self, product_id: str, k: int = 5) -> dict:
        k = max(1, min(int(k), 50))
        if product_id not in self.data.item2idx:
            return {"product_id": product_id, "error": "unknown product_id", "products": []}
        i = self.data.item2idx[product_id]
        sims = self.models["item_knn"].similar(i, k)
        source = "customers who bought this also bought (item-item CF)"
        if len(sims) < k:  # few co-purchases: fill with text similarity
            seen = {j for j, _ in sims} | {i}
            extra = [(j, s) for j, s in self.models["content"].similar(i, k * 2) if j not in seen]
            sims += extra[: k - len(sims)]
            source += " + similar product descriptions (content)"
        return {"product_id": product_id, "method": source,
                "products": [self._card(j, similarity=s) for j, s in sims]}

    def search(self, query: str, k: int = 5, max_price: float | None = None,
               min_rating: float | None = None) -> dict:
        k = max(1, min(int(k), 20))
        results = self.search_engine.search(query, k, max_price, min_rating)
        return {"query": query, "filters": {"max_price": max_price, "min_rating": min_rating},
                "products": results}

    def product_details(self, product_id: str) -> dict:
        if product_id not in self.data.item2idx:
            return {"product_id": product_id, "error": "unknown product_id"}
        row = self.items.iloc[self.data.item2idx[product_id]]
        card = self._card(self.data.item2idx[product_id])
        card.update({"categories": row.get("categories", ""),
                     "features": (row.get("features") or "")[:400],
                     "description": (row.get("description") or "")[:400]})
        return card

    def review_insights(self, product_id: str, question: str = "", k: int = 4) -> dict:
        return self.review_index.insights(product_id, question, max(1, min(int(k), 10)))

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path = config.MODELS_DIR / "shopsense.joblib") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=1)
        return path

    @staticmethod
    def load(path: Path = config.MODELS_DIR / "shopsense.joblib") -> "ShopSense":
        if not Path(path).exists():
            raise FileNotFoundError(f"No trained model at {path}. Run: python -m shopsense.train")
        return joblib.load(path)
