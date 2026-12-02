"""Show prices in Indian rupees and link products to amazon.in.

The Amazon Reviews 2023 dataset comes from amazon.com, so prices are in USD.
They are converted for display at a fixed rate you can change:

    SHOPSENSE_CURRENCY=INR   (default)  or  USD
    USD_TO_INR=95            (default; update it to today's rate)

Settings are read at call time, so changing them needs no retraining.
"""

from __future__ import annotations

import math
import os
from urllib.parse import quote_plus


def code() -> str:
    return os.getenv("SHOPSENSE_CURRENCY", "INR").upper()


def rate() -> float:
    """How many display-currency units one dataset dollar is worth."""
    return float(os.getenv("USD_TO_INR", "95")) if code() == "INR" else 1.0


def symbol() -> str:
    return "₹" if code() == "INR" else "$"


def to_display(usd: float | None) -> float | None:
    """Dataset price (USD) -> display currency, rounded like a shop would show it."""
    if usd is None or (isinstance(usd, float) and math.isnan(usd)):
        return None
    value = float(usd) * rate()
    return round(value) if code() == "INR" else round(value, 2)


def to_usd(amount: float | None) -> float | None:
    """Display-currency amount (e.g. a ₹ budget) -> USD, to filter the dataset."""
    return None if amount is None else float(amount) / rate()


def fmt(amount: float | None) -> str:
    if amount is None:
        return "price n/a"
    return f"₹{amount:,.0f}" if code() == "INR" else f"${amount:,.2f}"


def amazon_in_search_url(title: str) -> str | None:
    """Link to search this product on amazon.in (live price and availability)."""
    title = (title or "").strip()
    return f"https://www.amazon.in/s?k={quote_plus(title[:80])}" if title else None
