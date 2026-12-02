import numpy as np
import pandas as pd

from shopsense import data as d
from shopsense import metrics
from shopsense.recommenders import ItemKNN, Popularity, RecData, recommend


def test_k_core_removes_sparse_users_and_items():
    df = pd.DataFrame({"user_id": ["a", "a", "a", "b"], "item_id": ["x", "y", "z", "x"],
                       "rating": 5.0, "ts": [1, 2, 3, 4]})
    out = d.k_core(df, k_user=2, k_item=1)
    assert set(out.user_id) == {"a"}


def test_leave_last_out_is_time_ordered():
    df = pd.DataFrame({"user_id": ["u"] * 5, "item_id": list("abcde"), "rating": 5.0,
                       "ts": [5, 1, 4, 2, 3]})
    train, valid, test = d.leave_last_out(df)
    assert test.item_id.tolist() == ["a"]          # latest timestamp (5)
    assert valid.item_id.tolist() == ["c"]         # second latest (4)
    assert sorted(train.item_id) == ["b", "d", "e"]


def test_parse_price():
    assert d._parse_price("$1,299.99") == 1299.99
    assert d._parse_price(12) == 12.0
    assert np.isnan(d._parse_price(None)) and np.isnan(d._parse_price("None"))


def test_prepare_outputs(processed):
    out, stats = processed
    loaded = d.load_processed(out)
    assert stats["test"] == stats["users"] == stats["valid"]
    assert len(loaded["train"]) + len(loaded["valid"]) + len(loaded["test"]) == stats["interactions"]
    # no user's test item appears in their training history
    merged = loaded["test"].merge(loaded["train"], on=["user_id", "item_id"])
    assert merged.empty


def test_metrics():
    recs = np.array([[1, 2, 3], [4, 5, 6]])
    targets = np.array([2, 9])
    m = metrics.ranking_metrics(recs, targets, k=3)
    assert m["recall@3"] == 0.5
    assert abs(m["ndcg@3"] - 0.5 / np.log2(3)) < 1e-9
    assert metrics.coverage(recs, 10) == 0.6


def test_recommend_excludes_seen_items():
    inter = pd.DataFrame({"user_id": ["u1", "u1", "u2", "u2", "u3"],
                          "item_id": ["a", "b", "a", "c", "b"]})
    items = pd.DataFrame({"item_id": list("abcd"), "title": ["x"] * 4})
    data = RecData.build(inter, items)
    for model in (Popularity(), ItemKNN(neighbors=3)):
        model.fit(data)
        recs = recommend(model, data, np.array([0]), k=2)[0]
        assert not {data.item2idx["a"], data.item2idx["b"]} & set(recs)


def test_training_beats_popularity(trained):
    _, result = trained
    res = result["recsys"]["results"]
    assert set(res) == {"popularity", "item_knn", "pure_svd", "content", "hybrid"}
    best = max(r["ndcg@10"] for name, r in res.items() if name != "popularity")
    assert best > res["popularity"]["ndcg@10"]
    assert 0 <= result["sentiment"]["macro_f1"] <= 1
