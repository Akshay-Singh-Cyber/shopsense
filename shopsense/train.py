"""Train and evaluate everything, then save the serving bundle.

    python -m shopsense.train
    python -m shopsense.train --max-eval-users 10000     # faster on a laptop

Steps
  1. recommenders: validation tuning + test evaluation   -> reports/recsys_results.*
  2. sentiment classifier on review text                 -> reports/sentiment.*
  3. final models refit on ALL interactions + search + review index -> models/shopsense.joblib
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config, evaluate
from .data import load_processed
from .nlp import SentimentModel
from .service import ShopSense


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Train and evaluate ShopSense.")
    p.add_argument("--processed", default=str(config.PROCESSED_DIR))
    p.add_argument("--reports", default=str(config.REPORTS_DIR))
    p.add_argument("--model-out", default=str(config.MODELS_DIR / "shopsense.joblib"))
    p.add_argument("--max-eval-users", type=int, default=20000)
    p.add_argument("--tune-users", type=int, default=5000)
    p.add_argument("--factors", type=int, default=64, help="PureSVD latent factors")
    p.add_argument("--neighbors", type=int, default=100, help="ItemKNN neighbours per item")
    args = p.parse_args(argv)

    t0 = time.time()
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    data = load_processed(Path(args.processed))

    print("=== 1. Recommenders ===")
    rec = evaluate.run(data, reports, max_users=args.max_eval_users, tune_users=args.tune_users,
                       factors=args.factors, neighbors=args.neighbors)

    print("\n=== 2. Review sentiment ===")
    sentiment = SentimentModel()
    sent = sentiment.fit_evaluate(data["reviews"])
    print(sent["classification_report"])
    print("Words that most signal a negative review:", ", ".join(sent["top_negative_terms"][:10]))
    (reports / "sentiment.json").write_text(json.dumps(
        {k: v for k, v in sent.items() if k != "classification_report"}, indent=2))
    (reports / "sentiment.md").write_text(
        "# Review sentiment classifier (TF-IDF + Logistic Regression)\n\n```\n"
        + sent["classification_report"] + "```\n\n"
        + f"ROC-AUC: {sent['roc_auc']}\n\nNegative signals: {', '.join(sent['top_negative_terms'])}\n\n"
        + f"Positive signals: {', '.join(sent['top_positive_terms'])}\n")

    print("\n=== 3. Final models on all data + search + review index ===")
    service = ShopSense(data["items"], data["interactions"], data["reviews"],
                        rec["hybrid_weights"], sentiment, args.factors, args.neighbors)
    path = service.save(Path(args.model_out))
    print(f"Saved serving bundle -> {path}")
    print(f"Done in {time.time() - t0:.0f}s. Reports in {reports}/")
    return {"recsys": rec, "sentiment": sent, "model_path": str(path)}


if __name__ == "__main__":
    main()
