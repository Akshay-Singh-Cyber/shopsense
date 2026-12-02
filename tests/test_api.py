import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(trained, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained[0]))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    import app.main as main
    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["products"] > 0


def test_recommend_search_similar(client, service):
    user = next(iter(service.data.user2idx))
    assert len(client.get(f"/recommend/{user}?k=5").json()["products"]) == 5
    assert client.get("/search", params={"q": "racing", "max_price": 100}).status_code == 200
    pid = service.items.item_id[0]
    assert client.get(f"/products/{pid}/similar").status_code == 200
    assert client.get("/products/NOT_REAL_01/similar").status_code == 404


def test_assistant(client):
    r = client.post("/assistant", json={"message": "racing wheel under ₹8000"})
    assert r.status_code == 200 and r.json()["grounded"]
    assert client.post("/assistant", json={"message": ""}).status_code == 422
