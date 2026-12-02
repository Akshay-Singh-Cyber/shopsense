"""NLP: review sentiment classifier, product search, and retrieval over reviews (RAG).

SentimentModel  TF-IDF + Logistic Regression trained on review text, labels from stars
                (4-5 = positive, 1-2 = negative, 3 = neutral and left out).
ProductSearch   ranks products for a free-text query with filters (price, rating),
                blending text relevance with a small popularity/quality prior.
ReviewIndex     retrieves the most relevant real reviews of one product for a question,
                so the agent can answer "what do customers say about the battery?"
                with citations instead of guessing.

Optional dense embeddings: if `sentence-transformers` is installed and
SHOPSENSE_EMBEDDINGS=1, search blends TF-IDF with semantic embeddings.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from . import currency
from .recommenders import item_texts


# ---------------------------------------------------------------- sentiment

class SentimentModel:
    def __init__(self, max_features: int = 100000):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features,
                                          sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)

    @staticmethod
    def labels(reviews: pd.DataFrame) -> pd.DataFrame:
        df = reviews[reviews.rating != 3].copy()
        df["label"] = (df.rating >= 4).astype(int)
        df["doc"] = (df.title.fillna("") + ". " + df.text.fillna("")).str.strip()
        return df[df.doc.str.len() > 3]

    def fit_evaluate(self, reviews: pd.DataFrame, max_reviews: int = 200000,
                     seed: int = 42) -> dict:
        df = self.labels(reviews)
        if len(df) > max_reviews:
            df = df.sample(max_reviews, random_state=seed)
        if df.label.nunique() < 2:
            raise ValueError("Need both positive and negative reviews to train sentiment.")
        tr, te = train_test_split(df, test_size=0.2, stratify=df.label, random_state=seed)
        try:
            Xtr = self.vectorizer.fit_transform(tr.doc)
        except ValueError:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            Xtr = self.vectorizer.fit_transform(tr.doc)
        self.clf.fit(Xtr, tr.label)
        proba = self.clf.predict_proba(self.vectorizer.transform(te.doc))[:, 1]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(te.label, pred, labels=[0, 1]).ravel()
        report = {
            "train_reviews": int(len(tr)), "test_reviews": int(len(te)),
            "positive_share": round(float(df.label.mean()), 4),
            "precision_neg": round(precision_score(te.label, pred, pos_label=0, zero_division=0), 4),
            "recall_neg": round(recall_score(te.label, pred, pos_label=0, zero_division=0), 4),
            "f1_neg": round(f1_score(te.label, pred, pos_label=0, zero_division=0), 4),
            "macro_f1": round(f1_score(te.label, pred, average="macro"), 4),
            "roc_auc": round(roc_auc_score(te.label, proba), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "top_negative_terms": self.top_terms(negative=True),
            "top_positive_terms": self.top_terms(negative=False),
        }
        report["classification_report"] = classification_report(
            te.label, pred, target_names=["negative", "positive"], digits=4)
        return report

    def top_terms(self, n: int = 15, negative: bool = True) -> list[str]:
        coefs = self.clf.coef_[0]
        idx = np.argsort(coefs)[:n] if negative else np.argsort(-coefs)[:n]
        vocab = np.array(self.vectorizer.get_feature_names_out())
        return vocab[idx].tolist()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self.vectorizer.transform(texts))[:, 1]


# ---------------------------------------------------------------- product search

_PRICE_RE = re.compile(r"(?:under|below|less than|<|upto|up to|within|max)\s*(rs\.?|inr|\$|usd|₹)?\s*"
                       r"(\d[\d,]*(?:\.\d+)?)\s*(k|usd|dollars?|rs|rupees?|inr)?\b", re.IGNORECASE)


def parse_price_limit(query: str) -> float | None:
    """Budget in the display currency (rupees by default).

    'headset under ₹3000' -> 3000, 'under 3k' -> 3000, 'under $50' -> 50 dollars in rupees.
    """
    m = _PRICE_RE.search(query)
    if not m:
        return None
    value = float(m.group(2).replace(",", ""))
    unit = ((m.group(1) or "") + (m.group(3) or "")).lower()
    if "k" == (m.group(3) or "").lower():
        value *= 1000
    if "$" in unit or "usd" in unit or "dollar" in unit:
        value *= currency.rate()   # a dollar budget, converted to the display currency
    return value


class ProductSearch:
    def __init__(self, items: pd.DataFrame, use_embeddings: bool | None = None):
        self.items = items.reset_index(drop=True)
        texts = item_texts(self.items)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                          stop_words="english")
        self.T = normalize(self.vectorizer.fit_transform([t or "item" for t in texts]))
        # small prior: well-rated products with many ratings rank a little higher
        rn = np.log1p(self.items.get("rating_number", pd.Series(0, index=self.items.index)).fillna(0))
        ar = self.items.get("average_rating", pd.Series(0, index=self.items.index)).fillna(0)
        self.prior = (0.5 * rn / (rn.max() or 1) + 0.5 * ar / 5.0).to_numpy()
        self.embedder, self.E = None, None
        if use_embeddings is None:
            use_embeddings = os.getenv("SHOPSENSE_EMBEDDINGS") == "1"
        if use_embeddings:
            self._init_embeddings(texts)

    def _init_embeddings(self, texts):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("sentence-transformers not installed; using TF-IDF search only")
            return
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.E = self.embedder.encode(texts, batch_size=256, normalize_embeddings=True,
                                      show_progress_bar=True)

    def search(self, query: str, k: int = 5, max_price: float | None = None,
               min_rating: float | None = None, min_reviews: int = 0) -> list[dict]:
        rel = (self.T @ self.vectorizer.transform([query.lower()]).T).toarray().ravel()
        if self.E is not None:
            q = self.embedder.encode([query], normalize_embeddings=True)[0]
            rel = 0.5 * rel + 0.5 * (self.E @ q)
        score = rel * (0.8 + 0.2 * self.prior)
        mask = rel > 0
        price = self.items["price"]
        if max_price is not None:  # budget arrives in rupees; dataset prices are in USD
            mask &= (price.notna() & (price <= currency.to_usd(max_price))).to_numpy()
        if min_rating is not None:
            mask &= (self.items["average_rating"].fillna(0) >= min_rating).to_numpy()
        if min_reviews:
            mask &= (self.items["rating_number"].fillna(0) >= min_reviews).to_numpy()
        score = np.where(mask, score, -np.inf)
        top = [i for i in np.argsort(-score)[:k] if np.isfinite(score[i])]
        return [self.card(i, relevance=float(rel[i])) for i in top]

    def card(self, i: int, **extra) -> dict:
        r = self.items.iloc[i]
        price = None if pd.isna(r.get("price")) else float(r.get("price"))
        title = (r.get("title") or "")[:120]
        return {"product_id": r["item_id"], "title": title,
                "price": currency.to_display(price),
                "currency": currency.code(),
                "price_usd_in_dataset": None if price is None else round(price, 2),
                "amazon_in_search": currency.amazon_in_search_url(title),
                "average_rating": float(r.get("average_rating") or 0),
                "rating_count": int(r.get("rating_number") or 0),
                "store": r.get("store") or "", **{k: round(v, 4) for k, v in extra.items()}}


# ---------------------------------------------------------------- review retrieval (RAG)

class ReviewIndex:
    def __init__(self, reviews: pd.DataFrame, sentiment: SentimentModel | None = None):
        self.reviews = reviews.reset_index(drop=True).copy()
        docs = (self.reviews.title.fillna("") + ". " + self.reviews.text.fillna("")).str.lower()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                          stop_words="english", max_features=300000)
        self.R = normalize(self.vectorizer.fit_transform([d or "review" for d in docs]))
        if sentiment is not None:
            self.reviews["p_positive"] = sentiment.predict_proba(docs.tolist())
        else:
            self.reviews["p_positive"] = (self.reviews.rating >= 4).astype(float)
        self.by_item = self.reviews.groupby("item_id").indices

    def insights(self, item_id: str, question: str = "", k: int = 4) -> dict:
        idx = self.by_item.get(item_id)
        if idx is None or len(idx) == 0:
            return {"product_id": item_id, "reviews_found": 0, "evidence": []}
        sub = self.reviews.iloc[idx]
        if question.strip():
            q = self.vectorizer.transform([question.lower()])
            rel = (self.R[idx] @ q.T).toarray().ravel()
        else:
            rel = np.zeros(len(idx))
        # relevance first, then helpfulness: the most useful evidence for this question
        order = np.lexsort((-sub.helpful_vote.to_numpy(), -rel))[:k]
        evidence = [{
            "review_id": sub.iloc[j]["review_id"],
            "stars": int(sub.iloc[j]["rating"]),
            "helpful_votes": int(sub.iloc[j]["helpful_vote"]),
            "verified": bool(sub.iloc[j]["verified"]),
            "relevance": round(float(rel[j]), 3),
            "text": f"{sub.iloc[j]['title']}. {sub.iloc[j]['text']}"[:300],
        } for j in order]
        return {
            "product_id": item_id,
            "reviews_found": int(len(idx)),
            "average_stars": round(float(sub.rating.mean()), 2),
            "positive_share": round(float((sub.p_positive >= 0.5).mean()), 3),
            "evidence": evidence,
        }
