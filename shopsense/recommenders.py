"""Recommendation models, all with the same interface.

    model.fit(data)                -> learns from the user-item matrix (and item text)
    model.score(user_indices)      -> (n_users, n_items) array, higher = more relevant
    recommend(model, data, users)  -> top-k item indices per user, excluding items already seen

Models (from simplest to strongest):
  Popularity   recommend what most people interacted with (the baseline every model must beat)
  ItemKNN      "people who bought X also bought Y": item-item cosine similarity
  PureSVD      matrix factorization: compress the user-item matrix into k latent factors
  Content      TF-IDF on product text: recommend products similar to what the user liked
  Hybrid       weighted blend of the above, weights tuned on the validation set
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# ---------------------------------------------------------------- data container

@dataclass
class RecData:
    """Index maps plus the binary user-item matrix X (users x items)."""
    user2idx: dict
    item2idx: dict
    X: sp.csr_matrix
    item_text: list[str] = field(default_factory=list)

    @property
    def idx2item(self) -> np.ndarray:
        arr = np.empty(len(self.item2idx), dtype=object)
        for item, i in self.item2idx.items():
            arr[i] = item
        return arr

    @classmethod
    def build(cls, interactions: pd.DataFrame, items: pd.DataFrame) -> "RecData":
        item2idx = {it: i for i, it in enumerate(items["item_id"])}
        users = interactions["user_id"].unique()
        user2idx = {u: i for i, u in enumerate(users)}
        rows = interactions["user_id"].map(user2idx).to_numpy()
        cols = interactions["item_id"].map(item2idx).to_numpy()
        X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(user2idx), len(item2idx)))
        X.data[:] = 1.0  # implicit feedback: interacted or not
        return cls(user2idx, item2idx, X, item_texts(items))


def item_texts(items: pd.DataFrame) -> list[str]:
    """One text per product; the title counts double because it matters most."""
    empty = pd.Series("", index=items.index)
    cols = {c: items[c].fillna("").astype(str) if c in items else empty for c in
            ["title", "store", "categories", "features", "description"]}
    text = (cols["title"] + " " + cols["title"] + " " + cols["store"] + " " +
            cols["categories"] + " " + cols["features"] + " " + cols["description"].str[:300])
    return text.str.lower().tolist()


# ---------------------------------------------------------------- models

class Recommender:
    name = "base"

    def fit(self, data: RecData) -> "Recommender":
        raise NotImplementedError

    def score(self, users: np.ndarray, data: RecData) -> np.ndarray:
        raise NotImplementedError


class Popularity(Recommender):
    name = "popularity"

    def fit(self, data):
        self.counts = np.asarray(data.X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, users, data):
        return np.tile(self.counts, (len(users), 1))


class ItemKNN(Recommender):
    """Item-item collaborative filtering with cosine similarity, top-N neighbours per item."""
    name = "item_knn"

    def __init__(self, neighbors: int = 100, chunk: int = 512):
        self.neighbors, self.chunk = neighbors, chunk

    def fit(self, data):
        Xn = normalize(data.X.tocsc().astype(np.float32), norm="l2", axis=0)  # unit-length item columns
        XnT = Xn.T.tocsr()
        n_items = data.X.shape[1]
        k = min(self.neighbors, n_items - 1)
        rows, cols, vals = [], [], []
        for start in range(0, n_items, self.chunk):
            end = min(start + self.chunk, n_items)
            sims = (XnT[start:end] @ Xn).toarray()                  # (chunk x items) cosine similarity
            sims[np.arange(end - start), np.arange(start, end)] = 0  # an item is not its own neighbour
            top = np.argpartition(-sims, k, axis=1)[:, :k]
            for r in range(end - start):
                v = sims[r, top[r]]
                keep = v > 0
                rows.extend([start + r] * int(keep.sum()))
                cols.extend(top[r][keep])
                vals.extend(v[keep])
        self.S = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)),
                               shape=(n_items, n_items))
        return self

    def score(self, users, data):
        return (data.X[users] @ self.S).toarray()

    def similar(self, item_idx: int, k: int = 10) -> list[tuple[int, float]]:
        row = self.S.getrow(item_idx)
        order = np.argsort(-row.data)[:k]
        return [(int(row.indices[i]), float(row.data[i])) for i in order]


class PureSVD(Recommender):
    """Matrix factorization: X ~ U S V^T. A user's scores = x_u V^T V (fold-in)."""
    name = "pure_svd"

    def __init__(self, factors: int = 64, seed: int = 42):
        self.factors, self.seed = factors, seed

    def fit(self, data):
        f = max(2, min(self.factors, min(data.X.shape) - 1))
        svd = TruncatedSVD(n_components=f, random_state=self.seed)
        svd.fit(data.X)
        self.V = svd.components_.astype(np.float32)   # (factors x items) item embeddings
        return self

    def score(self, users, data):
        return np.asarray((data.X[users] @ self.V.T) @ self.V)


class ContentBased(Recommender):
    """TF-IDF on product text. User profile = average vector of products they interacted with."""
    name = "content"

    def __init__(self, max_features: int = 50000):
        self.max_features = max_features

    def fit(self, data):
        self.vectorizer = TfidfVectorizer(max_features=self.max_features, ngram_range=(1, 2),
                                          min_df=2, sublinear_tf=True, stop_words="english")
        try:
            self.T = self.vectorizer.fit_transform(data.item_text).astype(np.float32)
        except ValueError:  # vocabulary empty (e.g. no text): fall back to unigrams, min_df=1
            self.vectorizer = TfidfVectorizer(min_df=1)
            self.T = self.vectorizer.fit_transform([t or "item" for t in data.item_text])
        self.T = normalize(self.T)
        return self

    def score(self, users, data):
        profiles = normalize(data.X[users] @ self.T)
        return (profiles @ self.T.T).toarray()

    def similar(self, item_idx: int, k: int = 10) -> list[tuple[int, float]]:
        sims = (self.T[item_idx] @ self.T.T).toarray().ravel()
        sims[item_idx] = -1
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]


class Hybrid(Recommender):
    """Weighted sum of per-user max-normalized scores from several models."""
    name = "hybrid"

    def __init__(self, models: dict[str, Recommender], weights: dict[str, float]):
        self.models, self.weights = models, weights

    def fit(self, data):
        for m in self.models.values():
            if not hasattr(m, "_fitted"):
                m.fit(data)
                m._fitted = True
        return self

    def score(self, users, data):
        total = None
        for name, w in self.weights.items():
            if w == 0:
                continue
            s = self.models[name].score(users, data).astype(np.float32)
            s = s / (np.abs(s).max(axis=1, keepdims=True) + 1e-9)
            total = w * s if total is None else total + w * s
        return total


# ---------------------------------------------------------------- recommend

def recommend(model: Recommender, data: RecData, users: np.ndarray, k: int = 10,
              exclude: sp.csr_matrix | None = None, batch: int = 1024) -> np.ndarray:
    """Top-k item indices per user, never recommending an item the user already has."""
    exclude = data.X if exclude is None else exclude
    out = np.zeros((len(users), k), dtype=np.int64)
    for start in range(0, len(users), batch):
        u = users[start:start + batch]
        s = model.score(u, data).astype(np.float32)
        seen = exclude[u]
        s[seen.nonzero()] = -np.inf
        top = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1)
        out[start:start + len(u)] = np.take_along_axis(top, order, axis=1)
    return out
