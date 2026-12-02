"""Run everything in one command: data -> SQL analysis -> training/evaluation -> agent evaluation.

    python -m shopsense.pipeline --category Video_Games
    python -m shopsense.pipeline --synthetic           # offline smoke run, no download
"""

from __future__ import annotations

import argparse

from . import agent_eval, config, data, eda, train
from .service import ShopSense
from .synthetic import generate


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--category", default=config.DEFAULT_CATEGORY)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--synthetic", action="store_true", help="use generated data (no download)")
    p.add_argument("--max-eval-users", type=int, default=20000)
    p.add_argument("--agent-cases", type=int, default=20)
    a = p.parse_args(argv)

    config.ensure_dirs()
    if a.synthetic:
        reviews, meta = generate(config.RAW_DIR)
        data.prepare(reviews, meta, config.PROCESSED_DIR, k=a.k)
    else:
        data.main(["--category", a.category, "--k", str(a.k)])
    print("\n######## SQL analysis ########")
    eda.run()
    print("\n######## Training and evaluation ########")
    train.main(["--max-eval-users", str(a.max_eval_users)])
    if a.agent_cases > 0:
        print("\n######## Agent evaluation ########")
        agent_eval.run(ShopSense.load(), n=a.agent_cases)
    print(f"\nAll reports are in {config.REPORTS_DIR}/")


if __name__ == "__main__":
    main()
