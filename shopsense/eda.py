"""Exploratory analysis with SQL (SQLite, built into Python) plus charts.

Writes reports/eda.md and PNG charts. Every number comes from a SQL query,
so each finding can be shown and explained in an interview.

    python -m shopsense.eda
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .data import load_processed

QUERIES = {
    "overview": """
        SELECT COUNT(*)                AS interactions,
               COUNT(DISTINCT user_id) AS users,
               COUNT(DISTINCT item_id) AS items,
               ROUND(AVG(rating), 3)   AS avg_rating
        FROM interactions""",
    "rating_distribution": """
        SELECT CAST(rating AS INT) AS stars, COUNT(*) AS n,
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM interactions), 1) AS pct
        FROM interactions GROUP BY stars ORDER BY stars""",
    "top_products": """
        SELECT i.item_id, SUBSTR(it.title, 1, 60) AS title, COUNT(*) AS reviews,
               ROUND(AVG(i.rating), 2) AS avg_rating, it.price
        FROM interactions i LEFT JOIN items it ON it.item_id = i.item_id
        GROUP BY i.item_id ORDER BY reviews DESC LIMIT 10""",
    "user_activity": """
        SELECT CASE WHEN n < 6 THEN '1-5'
                    WHEN n < 11 THEN '6-10'
                    WHEN n < 21 THEN '11-20'
                    ELSE '21+' END AS interactions_per_user,
               COUNT(*) AS users
        FROM (SELECT user_id, COUNT(*) AS n FROM interactions GROUP BY user_id)
        GROUP BY interactions_per_user
        ORDER BY MIN(n)""",
    "price_vs_rating": """
        SELECT CASE WHEN price < 20 THEN 'a) < $20'
                    WHEN price < 50 THEN 'b) $20-50'
                    WHEN price < 100 THEN 'c) $50-100'
                    ELSE 'd) $100+' END AS price_band,
               COUNT(*) AS products,
               ROUND(AVG(average_rating), 2) AS avg_rating,
               ROUND(AVG(rating_number), 0) AS avg_rating_count
        FROM items WHERE price IS NOT NULL
        GROUP BY price_band ORDER BY price_band""",
    "monthly_activity": """
        SELECT STRFTIME('%Y-%m', ts / 1000, 'unixepoch') AS month, COUNT(*) AS reviews
        FROM interactions GROUP BY month ORDER BY month""",
    "verified_vs_rating": """
        SELECT verified, COUNT(*) AS reviews, ROUND(AVG(rating), 2) AS avg_rating,
               ROUND(AVG(helpful_vote), 2) AS avg_helpful_votes
        FROM reviews GROUP BY verified""",
    "concentration": """
        WITH c AS (SELECT item_id, COUNT(*) AS n FROM interactions GROUP BY item_id),
             r AS (SELECT n, ROW_NUMBER() OVER (ORDER BY n DESC) AS rk,
                          COUNT(*) OVER () AS total_items FROM c)
        SELECT ROUND(100.0 * SUM(CASE WHEN rk <= 0.2 * total_items THEN n ELSE 0 END)
                     / SUM(n), 1) AS pct_interactions_from_top20pct_items
        FROM r""",
}


def run(processed_dir: Path = config.PROCESSED_DIR, reports_dir: Path = config.REPORTS_DIR) -> dict:
    data = load_processed(processed_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(":memory:")
    data["interactions"].to_sql("interactions", con, index=False)
    data["items"].to_sql("items", con, index=False)
    data["reviews"].drop(columns=["text", "title"]).to_sql("reviews", con, index=False)
    con.execute("CREATE INDEX idx_inter_item ON interactions(item_id)")
    con.execute("CREATE INDEX idx_items_item ON items(item_id)")

    results = {name: pd.read_sql_query(sql, con) for name, sql in QUERIES.items()}
    con.close()

    ov = results["overview"].iloc[0]
    n_users, n_items, n_inter = int(ov["users"]), int(ov["items"]), int(ov["interactions"])
    sparsity = 100 * (1 - n_inter / (n_users * n_items))

    # charts
    rd = results["rating_distribution"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(rd["stars"].astype(str), rd["n"], color="#3b6ea8")
    ax.set_xlabel("stars"); ax.set_ylabel("reviews"); ax.set_title("Rating distribution")
    fig.tight_layout(); fig.savefig(reports_dir / "eda_ratings.png", dpi=150); plt.close(fig)

    counts = data["interactions"]["item_id"].value_counts().to_numpy()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(range(1, len(counts) + 1), counts, color="#3b6ea8")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("product rank"); ax.set_ylabel("interactions")
    ax.set_title("Long tail of product popularity")
    fig.tight_layout(); fig.savefig(reports_dir / "eda_long_tail.png", dpi=150); plt.close(fig)

    ma = results["monthly_activity"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(pd.to_datetime(ma["month"]), ma["reviews"], color="#3b6ea8")
    ax.set_ylabel("reviews"); ax.set_title("Reviews per month")
    fig.tight_layout(); fig.savefig(reports_dir / "eda_monthly.png", dpi=150); plt.close(fig)

    # markdown report: each query with its SQL and result
    lines = ["# Exploratory data analysis", "",
             f"- **{n_inter:,}** interactions, **{n_users:,}** users, **{n_items:,}** products",
             f"- Sparsity: **{sparsity:.2f}%** of the user-product matrix is empty",
             f"- Top 20% of products receive **{results['concentration'].iloc[0, 0]}%** of interactions",
             "", "![ratings](eda_ratings.png) ![long tail](eda_long_tail.png) ![monthly](eda_monthly.png)", ""]
    for name, sql in QUERIES.items():
        lines += [f"## {name.replace('_', ' ').title()}", "", "```sql", sql.strip(), "```", "",
                  results[name].to_markdown(index=False) if _has_tabulate()
                  else "```\n" + results[name].to_string(index=False) + "\n```", ""]
    (reports_dir / "eda.md").write_text("\n".join(lines))
    print("\n".join(lines[:6]))
    print(f"Saved {reports_dir}/eda.md and charts")
    return {"results": results, "sparsity": sparsity}


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default=str(config.PROCESSED_DIR))
    p.add_argument("--reports", default=str(config.REPORTS_DIR))
    a = p.parse_args()
    run(Path(a.processed), Path(a.reports))
