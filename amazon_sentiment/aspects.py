"""Aspect analysis: which product features do customers praise or complain about?

A small hand-built lexicon maps each aspect to the words customers use for
it. A review "mentions" an aspect if any of its words appear, and the
review's predicted sentiment is credited to that aspect.
"""

from __future__ import annotations

import re

import pandas as pd

from .config import CLEAN_COL, NEGATIVE, NEUTRAL, POSITIVE, SENTIMENT_COL

ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Price & value": ["price", "priced", "cheap", "expensive", "value", "money", "worth", "cost", "deal", "bucks"],
    "Build quality": ["quality", "build", "built", "sturdy", "flimsy", "cheaply", "solid", "material", "plastic"],
    "Durability": [
        "durable",
        "durability",
        "broke",
        "broken",
        "lasted",
        "lasts",
        "died",
        "stopped working",
        "defective",
    ],
    "Battery": ["battery", "batteries", "charge", "charging", "charger"],
    "Screen & display": ["screen", "display", "resolution", "glare", "brightness", "touchscreen", "e-ink"],
    "Sound": ["sound", "audio", "speaker", "speakers", "volume", "bass", "noise"],
    "Ease of use": [
        "easy",
        "simple",
        "intuitive",
        "setup",
        "set up",
        "install",
        "installed",
        "installation",
        "instructions",
    ],
    "Performance & speed": ["fast", "slow", "speed", "performance", "lag", "responsive", "quick", "quickly"],
    "Size & weight": ["size", "light", "lightweight", "heavy", "weight", "compact", "small", "length"],
    "Compatibility": ["compatible", "compatibility", "fits", "fit", "works with", "connect", "connection"],
    "Customer service": ["customer service", "support", "warranty", "return", "returned", "refund", "replacement"],
    "Shipping & packaging": ["shipping", "shipped", "delivery", "arrived", "package", "packaging", "box"],
}


def _compile(keywords: list[str]) -> re.Pattern:
    escaped = sorted((re.escape(k) for k in keywords), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


ASPECT_PATTERNS = {aspect: _compile(words) for aspect, words in ASPECT_KEYWORDS.items()}


def mentioned_aspects(text: str) -> list[str]:
    """All aspects whose keywords appear in ``text``."""
    return [aspect for aspect, pattern in ASPECT_PATTERNS.items() if pattern.search(text or "")]


def aspect_sentiment(df: pd.DataFrame, min_mentions: int = 1) -> pd.DataFrame:
    """Per aspect: mentions by sentiment and a net score from -100 to +100.

    Net score = (positive mentions - negative mentions) / all mentions * 100.
    """
    rows = []
    for aspect, pattern in ASPECT_PATTERNS.items():
        hits = df[df[CLEAN_COL].str.contains(pattern, na=False)]
        n = len(hits)
        if n < min_mentions:
            continue
        counts = hits[SENTIMENT_COL].value_counts()
        pos, neu, neg = (int(counts.get(label, 0)) for label in (POSITIVE, NEUTRAL, NEGATIVE))
        rows.append(
            {
                "Aspect": aspect,
                "Mentions": n,
                POSITIVE: pos,
                NEUTRAL: neu,
                NEGATIVE: neg,
                "Net_Score": round((pos - neg) / n * 100, 1),
            }
        )
    columns = ["Aspect", "Mentions", POSITIVE, NEUTRAL, NEGATIVE, "Net_Score"]
    return pd.DataFrame(rows, columns=columns).sort_values("Mentions", ascending=False).reset_index(drop=True)


def reviews_mentioning(df: pd.DataFrame, aspect: str, sentiment: str | None = None) -> pd.DataFrame:
    """Reviews that mention ``aspect``, optionally filtered by predicted sentiment."""
    mask = df[CLEAN_COL].str.contains(ASPECT_PATTERNS[aspect], na=False)
    if sentiment:
        mask &= df[SENTIMENT_COL] == sentiment
    return df[mask]
