"""Product-level scores and plain-English verdicts.

Two separate scores are reported so that "is the product good?" and "can I
trust these reviews?" are not mixed into one number:

* **Satisfaction (0-100)** - average predicted sentiment of the review text,
  where Positive = 100, Neutral = 50 and Negative = 0.
* **Review trust (0-100)** - 100 minus the average risk score from
  ``authenticity.py``. High means the reviews look genuine.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import NEGATIVE, NEUTRAL, POSITIVE, PRODUCT_COL, RATING_COL, SENTIMENT_COL, VERIFIED_COL

SENTIMENT_POINTS = {POSITIVE: 100, NEUTRAL: 50, NEGATIVE: 0}
MIN_REVIEWS_FOR_VERDICT = 5


def satisfaction_score(sentiments: pd.Series) -> float:
    points = sentiments.map(SENTIMENT_POINTS).dropna()
    return round(float(points.mean()), 1) if len(points) else float("nan")


def trust_score(risk_scores: pd.Series) -> float:
    return round(100 - float(risk_scores.mean()), 1) if len(risk_scores) else float("nan")


@dataclass(frozen=True)
class Verdict:
    label: str
    level: str  # "success", "warning" or "error" - maps to Streamlit alert boxes
    explanation: str


def verdict(n_reviews: int, satisfaction: float, trust: float) -> Verdict:
    """Turn the two scores into a short recommendation."""
    if n_reviews < MIN_REVIEWS_FOR_VERDICT:
        return Verdict(
            "Not enough reviews",
            "warning",
            f"Only {n_reviews} review(s). Scores on samples this small swing a lot with one review.",
        )
    if trust < 60:
        return Verdict(
            "Reviews look unreliable",
            "error",
            "Many reviews are unverified, duplicated or contradict their own star rating. "
            "Check other sources before trusting the rating.",
        )
    if satisfaction >= 75:
        return Verdict("Well reviewed", "success", "Customers are clearly happy and the reviews look genuine.")
    if satisfaction >= 50:
        return Verdict(
            "Mixed reviews",
            "warning",
            "Opinions are split. Read the aspect breakdown to see what people like and dislike.",
        )
    return Verdict("Poorly reviewed", "error", "Most customers describe a negative experience.")


def product_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per product with counts, shares and both scores."""

    def summarise(group: pd.DataFrame) -> pd.Series:
        shares = group[SENTIMENT_COL].value_counts(normalize=True)
        satisfaction = satisfaction_score(group[SENTIMENT_COL])
        trust = trust_score(group["Risk_Score"])
        return pd.Series(
            {
                "Reviews": len(group),
                "Avg_Stars": group[RATING_COL].mean() if RATING_COL in group else float("nan"),
                "Positive_%": shares.get(POSITIVE, 0) * 100,
                "Neutral_%": shares.get(NEUTRAL, 0) * 100,
                "Negative_%": shares.get(NEGATIVE, 0) * 100,
                "Verified_%": group[VERIFIED_COL].mean() * 100,
                "High_Risk_%": (group["Risk_Level"] == "High").mean() * 100,
                "Satisfaction": satisfaction,
                "Trust": trust,
                "Verdict": verdict(len(group), satisfaction, trust).label,
            }
        )

    rows = [summarise(group).rename(product) for product, group in df.groupby(PRODUCT_COL, sort=False)]
    summary = pd.DataFrame(rows)
    summary.index.name = PRODUCT_COL
    summary = summary.reset_index()
    summary["Reviews"] = summary["Reviews"].astype(int)
    return summary.sort_values(["Satisfaction", "Reviews"], ascending=False).reset_index(drop=True)


def star_display(avg_stars: float) -> str:
    """Render an average rating as five stars, e.g. 3.6 -> "★★★★☆"."""
    if pd.isna(avg_stars):
        return "n/a"
    full = int(round(avg_stars))
    return "★" * full + "☆" * (5 - full)
