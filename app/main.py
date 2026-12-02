"""ShopSense REST API.

    uvicorn app.main:app --reload
    open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from shopsense import __version__, config
from shopsense.agent import ShoppingAgent
from shopsense.llm import LLMClient, LLMError
from shopsense.service import ShopSense

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the trained bundle once at startup, not per request
    path = Path(os.getenv("MODEL_PATH", config.MODELS_DIR / "shopsense.joblib"))
    try:
        state["service"] = ShopSense.load(path)
    except FileNotFoundError as e:
        state["error"] = str(e)
    try:
        state["llm"] = LLMClient()
    except LLMError as e:
        state["llm_error"] = str(e)
    yield
    state.clear()


app = FastAPI(title="ShopSense API",
              description="Recommendations, search, review insights and an agentic shopping assistant.",
              version=__version__, lifespan=lifespan)


def svc() -> ShopSense:
    if "service" not in state:
        raise HTTPException(503, state.get("error", "Model not loaded"))
    return state["service"]


class AssistantRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000,
                         examples=["wireless gaming headset under ₹4000 with a good mic"])
    user_id: str | None = Field(None, max_length=100)


@app.get("/health")
def health():
    s = state.get("service")
    llm = state.get("llm")
    return {"status": "ok" if s else "model_not_loaded",
            "products": len(s.items) if s else 0,
            "users": len(s.data.user2idx) if s else 0,
            "hybrid_weights": s.hybrid_weights if s else None,
            "llm": f"{llm.provider}:{llm.model}" if llm else state.get("llm_error")}


@app.get("/recommend/{user_id}")
def recommend(user_id: str, k: int = Query(10, ge=1, le=50),
              model: str = Query("hybrid", pattern="^(hybrid|item_knn|pure_svd|content|popularity)$")):
    return svc().recommend_for_user(user_id, k, model)


@app.get("/products/{product_id}")
def product(product_id: str):
    out = svc().product_details(product_id)
    if out.get("error"):
        raise HTTPException(404, out["error"])
    return out


@app.get("/products/{product_id}/similar")
def similar(product_id: str, k: int = Query(10, ge=1, le=50)):
    out = svc().similar_products(product_id, k)
    if out.get("error"):
        raise HTTPException(404, out["error"])
    return out


@app.get("/products/{product_id}/reviews")
def reviews(product_id: str, question: str = Query("", max_length=200), k: int = Query(4, ge=1, le=10)):
    if not svc().has_product(product_id):
        raise HTTPException(404, "unknown product_id")
    return svc().review_insights(product_id, question, k)


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(10, ge=1, le=20),
           max_price: float | None = Query(None, gt=0, description="budget in INR"), min_rating: float | None = Query(None, ge=1, le=5)):
    return svc().search(q, k, max_price, min_rating)


@app.post("/assistant")
def assistant(req: AssistantRequest):
    if "llm" not in state:
        raise HTTPException(503, state.get("llm_error", "LLM not configured"))
    try:
        return ShoppingAgent(svc(), state["llm"]).run(req.message.strip(), req.user_id)
    except LLMError as e:
        raise HTTPException(502, f"LLM provider error: {e}")
