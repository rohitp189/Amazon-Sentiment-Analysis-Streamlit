"""Heuristic review-authenticity signals.

The dataset has no ground-truth "fake" label, so this module does not claim
to detect fake reviews. It flags reviews that show common warning signs, each
of which is easy to explain to a reader:

==================  ======  ===========================================================
Signal              Weight  Why it is suspicious
==================  ======  ===========================================================
Unverified          25      No "Verified Purchase" marker, so the reviewer may not own it
Rating mismatch     30      Star rating contradicts the text (5 stars, angry text)
Duplicate text      25      Same text posted more than once
Very short          15      Fewer than 8 words: generic praise is cheap to fake
Shouting            10      Mostly capital letters or repeated "!!!"
==================  ======  ===========================================================

The weights add up to a 0-100 risk score per review.
"""

from __future__ import annotations

import re

import pandas as pd

from .config import (
    CLEAN_COL,
    CONFIDENCE_COL,
    NEGATIVE,
    POSITIVE,
    RATING_COL,
    SENTIMENT_COL,
    VERIFIED_COL,
)

SIGNAL_WEIGHTS = {
    "Unverified": 25,
    "Rating mismatch": 30,
    "Duplicate text": 25,
    "Very short": 15,
    "Shouting": 10,
}
SHORT_REVIEW_WORDS = 8
MISMATCH_MIN_CONFIDENCE = 0.5
RISK_LEVELS = [(60, "High"), (30, "Medium"), (0, "Low")]

_REPEATED_BANG_RE = re.compile(r"!{3,}")


def is_shouting(text: str) -> bool:
    """Mostly upper-case text (at least 20 letters) or three or more "!" in a row."""
    letters = [c for c in text if c.isalpha()]
    mostly_caps = len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.6
    return mostly_caps or bool(_REPEATED_BANG_RE.search(text))


def rating_mismatch(df: pd.DataFrame) -> pd.Series:
    """Stars and text disagree in direction, and the model is reasonably sure."""
    if RATING_COL not in df.columns or SENTIMENT_COL not in df.columns:
        return pd.Series(False, index=df.index)
    confident = df.get(CONFIDENCE_COL, pd.Series(1.0, index=df.index)) >= MISMATCH_MIN_CONFIDENCE
    stars = df[RATING_COL]
    praised_but_negative = (stars >= 4) & (df[SENTIMENT_COL] == NEGATIVE)
    panned_but_positive = (stars <= 2) & (df[SENTIMENT_COL] == POSITIVE)
    return ((praised_but_negative | panned_but_positive) & confident).fillna(False)


def add_risk_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Add one boolean column per signal, a 0-100 ``Risk_Score`` and a ``Risk_Level``."""
    df = df.copy()
    normalised = df[CLEAN_COL].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()

    df["Unverified"] = ~df[VERIFIED_COL]
    df["Rating mismatch"] = rating_mismatch(df)
    df["Duplicate text"] = normalised.duplicated(keep=False) & (normalised != "")
    df["Very short"] = df[CLEAN_COL].str.split().str.len() < SHORT_REVIEW_WORDS
    df["Shouting"] = df[CLEAN_COL].map(is_shouting)

    df["Risk_Score"] = sum(df[signal].astype(int) * weight for signal, weight in SIGNAL_WEIGHTS.items())
    df["Risk_Level"] = df["Risk_Score"].map(risk_level)
    df["Risk_Reasons"] = df[list(SIGNAL_WEIGHTS)].apply(
        lambda row: ", ".join(signal for signal, flagged in row.items() if flagged), axis=1
    )
    return df


def risk_level(score: float) -> str:
    for threshold, level in RISK_LEVELS:
        if score >= threshold:
            return level
    return "Low"


def signal_summary(df: pd.DataFrame) -> pd.DataFrame:
    """How many reviews trip each signal."""
    total = len(df)
    rows = [
        {"Signal": s, "Reviews": int(df[s].sum()), "Share": df[s].mean() if total else 0.0, "Weight": w}
        for s, w in SIGNAL_WEIGHTS.items()
    ]
    return pd.DataFrame(rows)
