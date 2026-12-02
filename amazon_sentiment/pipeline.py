"""End-to-end analysis: raw reviews in, scored and flagged reviews out."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .authenticity import add_risk_signals
from .config import DATA_PATH, TRUE_SENTIMENT_COL
from .evaluation import out_of_fold_predictions
from .model import BaselineSentimentModel, TransformerSentimentModel, add_predictions, load_or_train_baseline
from .preprocessing import has_ratings, load_reviews

BASELINE, TRANSFORMER = "baseline", "transformer"
MIN_REVIEWS_PER_CLASS_FOR_CV = 5


@dataclass
class AnalysisResult:
    reviews: pd.DataFrame
    method: str


def _can_cross_validate(df: pd.DataFrame) -> bool:
    if not has_ratings(df):
        return False
    counts = df[TRUE_SENTIMENT_COL].value_counts()
    return len(counts) >= 2 and counts.min() >= MIN_REVIEWS_PER_CLASS_FOR_CV


def analyze(df: pd.DataFrame, engine: str = BASELINE, model=None) -> AnalysisResult:
    """Predict sentiment for every review and add authenticity signals.

    With the baseline engine and a rated dataset, each review is scored by a
    model trained on the *other* reviews (5-fold cross-validation), so the
    predictions are honest and can be compared with the star ratings.
    Without ratings, the model trained on the bundled dataset is used.
    """
    if engine == TRANSFORMER:
        model = model or TransformerSentimentModel()
        scored = add_predictions(df, model)
        method = f"{model.name}, zero-shot (not trained on this data)"
    elif model is not None:
        scored = add_predictions(df, model)
        method = f"{getattr(model, 'name', type(model).__name__)}, pre-trained model"
    elif _can_cross_validate(df):
        scored = out_of_fold_predictions(df)
        method = f"{BaselineSentimentModel.name}, 5-fold out-of-fold predictions on this file"
    else:
        model = load_or_train_baseline(load_reviews(DATA_PATH))
        scored = add_predictions(df, model)
        method = f"{model.name}, trained on the bundled Amazon dataset"
    return AnalysisResult(reviews=add_risk_signals(scored), method=method)
