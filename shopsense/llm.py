"""One small client for any OpenAI-compatible chat API, with tool (function) calling.

Gemini, Groq and Ollama all expose an OpenAI-compatible /chat/completions endpoint,
so one client works for all of them; switch with environment variables:

    LLM_PROVIDER=gemini   GEMINI_API_KEY=...   (free key from Google AI Studio)
    LLM_PROVIDER=groq     GROQ_API_KEY=...     (free key from console.groq.com)
    LLM_PROVIDER=ollama                        (local: `ollama pull qwen2.5:7b`)
    LLM_PROVIDER=openai_compatible LLM_BASE_URL=... LLM_API_KEY=...
    LLM_PROVIDER=mock                          (offline rule-based stand-in, no key)
    LLM_MODEL=...                              (override the default model name)

Model names change often. List what your key can use:
    python -m shopsense.llm --list-models
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid

import requests

PROVIDERS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "key_env": "GEMINI_API_KEY", "model": "gemini-3.5-flash-lite"},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-20b"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "model": "qwen2.5:7b"},
    "openai_compatible": {"base_url": None, "key_env": "LLM_API_KEY", "model": None},
    "mock": {"base_url": None, "key_env": None, "model": "mock-rules"},
}


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 api_key: str | None = None, base_url: str | None = None,
                 timeout: int = 60, temperature: float = 0.1):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()
        if self.provider not in PROVIDERS:
            raise LLMError(f"Unknown LLM_PROVIDER '{self.provider}'. Options: {list(PROVIDERS)}")
        cfg = PROVIDERS[self.provider]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or cfg["base_url"] or "").rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or cfg["model"]
        self.api_key = api_key or (os.getenv(cfg["key_env"]) if cfg["key_env"] else None)
        self.timeout, self.temperature = timeout, temperature
        if self.provider == "mock":
            self._mock = MockLLM()
        elif cfg["key_env"] and not self.api_key:
            raise LLMError(f"Set {cfg['key_env']} for provider '{self.provider}'.")
        elif not self.base_url or not self.model:
            raise LLMError("Set LLM_BASE_URL and LLM_MODEL for openai_compatible.")

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Returns {"content": str, "tool_calls": [{"id", "name", "arguments": dict}]}."""
        if self.provider == "mock":
            return self._mock.chat(messages, tools)
        body = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        last_error = None
        for attempt in range(4):  # retry with exponential backoff on rate limits / server errors
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=self._headers(),
                                  json=body, timeout=self.timeout)
            except requests.RequestException as e:
                last_error = str(e)
            else:
                if r.status_code == 200:
                    return self._parse(r.json())
                last_error = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
                wait = float(r.headers.get("retry-after", 0) or 0) or 2 ** attempt
                time.sleep(min(wait, 20))
                continue
            time.sleep(2 ** attempt)
        raise LLMError(f"{self.provider} call failed: {last_error}")

    @staticmethod
    def _parse(resp: dict) -> dict:
        msg = resp["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except json.JSONDecodeError:
                args = {"_invalid_json": raw}
            calls.append({"id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                          "name": fn.get("name"), "arguments": args,
                          # Gemini 3 attaches a thought signature that must be sent back unchanged
                          "extra_content": tc.get("extra_content")})
        return {"content": msg.get("content") or "", "tool_calls": calls}

    def list_models(self) -> list[str]:
        if self.provider == "mock":
            return ["mock-rules"]
        r = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=self.timeout)
        r.raise_for_status()
        return sorted(m.get("id", "") for m in r.json().get("data", []))


# ---------------------------------------------------------------- offline stand-in

_PID = re.compile(r"\b(?=[A-Z0-9]*\d)[A-Z0-9]{10}\b")  # product ids contain a digit
_UID = re.compile(r"\buser[_ ]?id[:= ]+(\S+)", re.IGNORECASE)


class MockLLM:
    """Deterministic rule-based 'LLM' so the agent, tests and API run with no key.

    It picks one tool from keywords, then writes an answer that cites only what the
    tool returned. A real LLM replaces this for the actual demo.
    """

    def chat(self, messages: list[dict], tools=None) -> dict:
        last = messages[-1]
        if last["role"] == "tool":
            return {"content": self._answer(json.loads(last["content"])), "tool_calls": []}
        text = last["content"]
        ids = _PID.findall(text)
        low = text.lower()
        user = _UID.search(" ".join(m["content"] for m in messages if m["role"] == "system"))
        if ids and any(w in low for w in ["review", "say", "customers", "battery", "quality",
                                          "complain", "worth", "good"]):
            call = ("review_insights", {"product_id": ids[0], "question": text})
        elif ids and any(w in low for w in ["similar", "like", "alternative", "instead"]):
            call = ("similar_products", {"product_id": ids[0], "k": 5})
        elif ids:
            call = ("product_details", {"product_id": ids[0]})
        elif user and any(w in low for w in ["recommend", "for me", "suggest something", "what should i"]):
            call = ("recommend_for_user", {"user_id": user.group(1).strip(".,"), "k": 5})
        else:
            from .nlp import parse_price_limit
            args = {"query": re.sub(r"(under|below|less than|within|upto|up to|max)\s*(rs\.?|inr|\$|usd|₹)?\s*[\d,]+\s*(k|rs|rupees?|inr|usd|dollars?)?\b",
                                    "", text, flags=re.I).strip(),
                    "k": 5}
            limit = parse_price_limit(text)
            if limit:
                args["max_price"] = limit
            call = ("search_products", args)
        return {"content": "", "tool_calls": [{"id": f"call_{uuid.uuid4().hex[:8]}",
                                                "name": call[0], "arguments": call[1]}]}

    @staticmethod
    def _answer(result: dict) -> str:
        if result.get("error"):
            return f"Sorry, I couldn't find that: {result['error']}."
        if "evidence" in result:
            if not result["evidence"]:
                return "I found no reviews for that product."
            quotes = "; ".join(f"\"{e['text'][:90]}\" ({e['stars']} stars, review {e['review_id']})"
                               for e in result["evidence"][:3])
            return (f"For [{result['product_id']}], {result['reviews_found']} reviews average "
                    f"{result.get('average_stars')} stars and {result.get('positive_share', 0):.0%} are "
                    f"positive. Customers say: {quotes}.")
        prods = result.get("products") or ([result] if result.get("product_id") else [])
        if not prods:
            return "I couldn't find products matching that. Try a broader description or a higher budget."
        from . import currency
        lines = [f"- [{p['product_id']}] {p.get('title', '')} - {currency.fmt(p.get('price'))}, "
                 f"{p.get('average_rating', 0)} stars ({p.get('rating_count', 0)} ratings)"
                 + (f"\n  check live price: {p['amazon_in_search']}" if p.get("amazon_in_search") else "")
                 for p in prods[:5]]
        return ("Here are the best matches (prices converted from the dataset's US prices):\n"
                + "\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--ping", action="store_true", help="send one test message")
    a = p.parse_args()
    client = LLMClient()
    print(f"provider={client.provider} model={client.model} base_url={client.base_url}")
    if a.list_models:
        print("\n".join(client.list_models()))
    if a.ping:
        print(client.chat([{"role": "user", "content": "Reply with the single word: ready"}])["content"])


if __name__ == "__main__":
    main()
