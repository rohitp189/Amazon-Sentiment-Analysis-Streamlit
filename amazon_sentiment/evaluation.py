"""Honest model evaluation with stratified cross-validation.

Every number reported by this project comes from out-of-fold predictions:
each review is scored by a model that never saw it during training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import CLEAN_COL, CONFIDENCE_COL, LABELS, RANDOM_STATE, SENTIMENT_COL, TRUE_SENTIMENT_COL
from .model import build_baseline_pipeline


def candidate_models() -> dict[str, Pipeline]:
    """Models compared in the notebook. The last one is the project's chosen model."""

    def tfidf() -> TfidfVectorizer:
        return TfidfVectorizer(min_df=2, max_df=0.9, sublinear_tf=True, strip_accents="unicode")

    return {
        "Majority class (always Positive)": Pipeline(
            [("tfidf", tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "TF-IDF + Naive Bayes": Pipeline([("tfidf", tfidf()), ("clf", ComplementNB())]),
        "TF-IDF + Linear SVM": Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(class_weight="balanced", C=0.5))]),
        "TF-IDF + Logistic Regression": build_baseline_pipeline(),
    }


def _cv(n_splits: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def score(y_true, y_pred) -> dict[str, float]:
    """Headline metrics. Macro F1 is the main one because the classes are imbalanced."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "Negative recall": _recall(y_true, y_pred, LABELS[0]),
    }


def _recall(y_true, y_pred, label: str) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true == label
    return float((y_pred[mask] == label).mean()) if mask.any() else float("nan")


def compare_models(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Cross-validated comparison of all candidate models, best macro F1 first."""
    X, y = df[CLEAN_COL], df[TRUE_SENTIMENT_COL]
    rows = []
    for name, pipeline in candidate_models().items():
        y_pred = cross_val_predict(clone(pipeline), X, y, cv=_cv(n_splits))
        rows.append({"Model": name, **score(y, y_pred)})
    return pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)


def out_of_fold_predictions(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Predict every labelled review with a model that did not train on it.

    Using these (rather than predicting the training data) is what makes
    the rating-vs-text mismatch check in ``authenticity.py`` meaningful.
    """
    labelled = df.dropna(subset=[TRUE_SENTIMENT_COL])
    min_class = labelled[TRUE_SENTIMENT_COL].value_counts().min()
    n_splits = int(min(n_splits, min_class))
    if n_splits < 2 or labelled[TRUE_SENTIMENT_COL].nunique() < 2:
        raise ValueError("Not enough labelled reviews per class for cross-validation.")

    proba = cross_val_predict(
        build_baseline_pipeline(),
        labelled[CLEAN_COL],
        labelled[TRUE_SENTIMENT_COL],
        cv=_cv(n_splits),
        method="predict_proba",
    )
    classes = np.array(sorted(labelled[TRUE_SENTIMENT_COL].unique()))
    out = df.copy()
    out.loc[labelled.index, SENTIMENT_COL] = classes[proba.argmax(axis=1)]
    out.loc[labelled.index, CONFIDENCE_COL] = proba.max(axis=1).round(4)
    return out


def evaluation_report(df: pd.DataFrame) -> dict:
    """Metrics, per-class report and confusion matrix for predictions already in ``df``."""
    scored = df.dropna(subset=[TRUE_SENTIMENT_COL, SENTIMENT_COL])
    y_true, y_pred = scored[TRUE_SENTIMENT_COL], scored[SENTIMENT_COL]
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    matrix = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=LABELS),
        index=pd.Index(LABELS, name="Actual (from stars)"),
        columns=pd.Index(LABELS, name="Predicted (from text)"),
    )
    per_class = pd.DataFrame(report).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]]
    per_class["support"] = per_class["support"].astype(int)
    return {"metrics": score(y_true, y_pred), "per_class": per_class, "confusion_matrix": matrix}
