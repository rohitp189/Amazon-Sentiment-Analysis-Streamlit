"""Loading, validating and cleaning review data."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import IO

import pandas as pd

from .config import (
    CLEAN_COL,
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    PRODUCT_COL,
    RATING_COL,
    REVIEW_COL,
    TRUE_SENTIMENT_COL,
    VERIFIED_COL,
)

_VERIFIED_RE = re.compile(r"\bverified purchase\b\.?", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def is_verified(review: str) -> bool:
    """Return True if the review text carries Amazon's "Verified Purchase" marker."""
    return bool(_VERIFIED_RE.search(review or ""))


def clean_text(review: str) -> str:
    """Normalise a review for modelling.

    Decodes HTML entities (``&#34;`` -> ``"``), removes HTML tags and the
    "Verified Purchase" marker (so the model cannot learn from it), and
    collapses whitespace. Punctuation is kept on purpose: "!" and "?" carry
    sentiment, and the TF-IDF tokenizer ignores the rest anyway.
    """
    text = html.unescape(review or "")
    text = _HTML_TAG_RE.sub(" ", text)
    text = _VERIFIED_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def star_to_sentiment(stars: float) -> str:
    """Map a 1-5 star rating to a sentiment class (1-2 negative, 3 neutral, 4-5 positive)."""
    if stars >= 4:
        return POSITIVE
    if stars <= 2:
        return NEGATIVE
    return NEUTRAL


def load_reviews(source: str | Path | IO) -> pd.DataFrame:
    """Read a reviews CSV and return a validated, cleaned DataFrame.

    Only the ``Review`` column is required. ``Product_Name`` defaults to
    "All reviews" and ``Star_Rating`` is optional (without it the model can
    still predict sentiment, but accuracy cannot be measured).
    """
    df = pd.read_csv(source, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return prepare_reviews(df)


def prepare_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns and add cleaned text, verified flag and rating-based sentiment."""
    if REVIEW_COL not in df.columns:
        raise ValueError(f"CSV must contain a '{REVIEW_COL}' column. Found: {', '.join(map(str, df.columns))}")

    df = df.copy()
    df[REVIEW_COL] = df[REVIEW_COL].fillna("").astype(str)
    df = df[df[REVIEW_COL].str.strip() != ""].reset_index(drop=True)

    if PRODUCT_COL not in df.columns:
        df[PRODUCT_COL] = "All reviews"
    df[PRODUCT_COL] = df[PRODUCT_COL].fillna("Unknown product").astype(str)

    if RATING_COL in df.columns:
        df[RATING_COL] = pd.to_numeric(df[RATING_COL], errors="coerce")
        invalid = df[RATING_COL].notna() & ~df[RATING_COL].between(1, 5)
        df.loc[invalid, RATING_COL] = pd.NA
        df[TRUE_SENTIMENT_COL] = df[RATING_COL].map(lambda s: star_to_sentiment(s) if pd.notna(s) else None)

    df[CLEAN_COL] = df[REVIEW_COL].map(clean_text)
    df[VERIFIED_COL] = df[REVIEW_COL].map(is_verified)
    df["Word_Count"] = df[CLEAN_COL].str.split().str.len()
    return df


def has_ratings(df: pd.DataFrame) -> bool:
    """True when the data has usable star ratings for evaluation."""
    return RATING_COL in df.columns and df[RATING_COL].notna().any()
