"""Builds a small synthetic dataset and trains every component once per test session.

The synthetic data only checks that the pipeline works end to end. Real results come
from the real Amazon data (see README).
"""

import os

import pytest

os.environ.setdefault("LLM_PROVIDER", "mock")

from shopsense import data as data_mod  # noqa: E402
from shopsense import train as train_mod  # noqa: E402
from shopsense.service import ShopSense  # noqa: E402
from shopsense.synthetic import generate  # noqa: E402


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("shopsense")


@pytest.fixture(scope="session")
def processed(workdir):
    reviews, meta = generate(workdir / "raw", n_users=200, n_items=80, seed=1)
    out = workdir / "processed"
    stats = data_mod.prepare(reviews, meta, out, k=5)
    return out, stats


@pytest.fixture(scope="session")
def trained(workdir, processed):
    out, _ = processed
    model_path = workdir / "models" / "shopsense.joblib"
    result = train_mod.main(["--processed", str(out), "--reports", str(workdir / "reports"),
                             "--model-out", str(model_path), "--factors", "16"])
    return model_path, result


@pytest.fixture(scope="session")
def service(trained):
    return ShopSense.load(trained[0])
