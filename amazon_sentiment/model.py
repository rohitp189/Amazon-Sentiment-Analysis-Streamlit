"""Sentiment models.

Two engines are available:

* ``BaselineSentimentModel`` - TF-IDF + logistic regression trained on the
  star ratings in the dataset. Trains in a few seconds on a laptop, runs
  offline and is the model evaluated in the notebook and README.
* ``TransformerSentimentModel`` - the pretrained
  ``nlptown/bert-base-multilingual-uncased-sentiment`` model from Hugging Face,
  which predicts 1-5 stars. Optional: needs ``torch`` and ``transformers``
  (see ``requirements-transformer.txt``) and downloads ~670 MB on first use.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import CLEAN_COL, CONFIDENCE_COL, MODEL_PATH, SENTIMENT_COL, TRUE_SENTIMENT_COL
from .preprocessing import star_to_sentiment

TRANSFORMER_MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"


def build_baseline_pipeline() -> Pipeline:
    """TF-IDF on words followed by class-balanced logistic regression.

    ``class_weight="balanced"`` matters here: about 77% of reviews are
    positive, so an unweighted model learns to say "Positive" for almost
    everything and never finds the neutral and negative reviews.

    Settings were picked with 5-fold cross-validation (see the notebook):
    unigrams beat bi-grams and character n-grams on macro F1 on this small
    dataset, and C=3 was the best regularisation strength tried.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 1),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(class_weight="balanced", C=3.0, max_iter=2000),
            ),
        ]
    )


class BaselineSentimentModel:
    """Thin wrapper around the scikit-learn pipeline with save/load helpers."""

    name = "TF-IDF + Logistic Regression"

    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline or build_baseline_pipeline()

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> BaselineSentimentModel:
        self.pipeline.fit(list(texts), list(labels))
        return self

    @classmethod
    def train(cls, df: pd.DataFrame) -> BaselineSentimentModel:
        """Train on a prepared DataFrame that has star ratings."""
        labelled = df.dropna(subset=[TRUE_SENTIMENT_COL])
        if labelled[TRUE_SENTIMENT_COL].nunique() < 2:
            raise ValueError("Training needs reviews from at least two sentiment classes.")
        return cls().fit(labelled[CLEAN_COL], labelled[TRUE_SENTIMENT_COL])

    def predict(self, texts: Iterable[str]) -> tuple[list[str], list[float]]:
        texts = list(texts)
        if not texts:
            return [], []
        proba = self.pipeline.predict_proba(texts)
        classes = self.pipeline.classes_
        best = proba.argmax(axis=1)
        return [str(classes[i]) for i in best], proba.max(axis=1).round(4).tolist()

    def top_terms(self, n: int = 15) -> pd.DataFrame:
        """Most influential words per class - useful to explain the model."""
        vocab = np.array(self.pipeline.named_steps["tfidf"].get_feature_names_out())
        clf = self.pipeline.named_steps["clf"]
        rows = []
        for idx, label in enumerate(clf.classes_):
            weights = clf.coef_[idx]
            for rank, j in enumerate(np.argsort(weights)[::-1][:n], start=1):
                rows.append({"Sentiment": label, "Rank": rank, "Term": vocab[j], "Weight": weights[j]})
        return pd.DataFrame(rows)

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or MODEL_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "sklearn_version": sklearn.__version__}, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> BaselineSentimentModel:
        """Load a saved model. Raises ``ValueError`` if it was saved by another scikit-learn version."""
        saved = joblib.load(path or MODEL_PATH)
        if not isinstance(saved, dict) or saved.get("sklearn_version") != sklearn.__version__:
            raise ValueError("Saved model was created with a different scikit-learn version.")
        return cls(saved["pipeline"])


_STAR_LABEL_RE = re.compile(r"(\d)")


def parse_star_label(label: str) -> int:
    """Turn the transformer's label ("1 star" ... "5 stars") into an integer."""
    match = _STAR_LABEL_RE.search(label)
    if not match:
        raise ValueError(f"Unexpected model label: {label!r}")
    return int(match.group(1))


class TransformerSentimentModel:
    """Pretrained multilingual BERT that predicts a 1-5 star rating per review.

    The original app multiplied the model's *confidence* by 5 and treated that
    as the rating, so a confident 1-star prediction became "Very Positive".
    Here the predicted *label* gives the stars and the score is kept as the
    confidence.
    """

    name = "BERT (nlptown, pretrained)"

    def __init__(self, classifier: Callable | None = None, batch_size: int = 16):
        if classifier is None:
            classifier = self._load_pipeline()
        self.classifier = classifier
        self.batch_size = batch_size

    @staticmethod
    def _load_pipeline() -> Callable:
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise ImportError(
                "The transformer engine needs extra packages. Run: pip install -r requirements-transformer.txt"
            ) from exc
        device = 0 if torch.cuda.is_available() else -1
        return pipeline("sentiment-analysis", model=TRANSFORMER_MODEL_NAME, device=device)

    def predict_stars(self, texts: Iterable[str]) -> tuple[list[int], list[float]]:
        results = self.classifier(list(texts), truncation=True, max_length=512, batch_size=self.batch_size)
        stars = [parse_star_label(r["label"]) for r in results]
        scores = [round(float(r["score"]), 4) for r in results]
        return stars, scores

    def predict(self, texts: Iterable[str]) -> tuple[list[str], list[float]]:
        stars, scores = self.predict_stars(texts)
        return [star_to_sentiment(s) for s in stars], scores


def transformer_available() -> bool:
    """True if the optional transformer dependencies are installed."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def load_or_train_baseline(train_df: pd.DataFrame, path: Path | None = None) -> BaselineSentimentModel:
    """Load the saved baseline model, or (re)train and save it if it is missing or outdated."""
    path = Path(path or MODEL_PATH)
    if path.exists():
        try:
            return BaselineSentimentModel.load(path)
        except ValueError:
            pass  # saved with another scikit-learn version: retrain below
    model = BaselineSentimentModel.train(train_df)
    model.save(path)
    return model


def add_predictions(df: pd.DataFrame, model) -> pd.DataFrame:
    """Return a copy of ``df`` with predicted sentiment and confidence columns."""
    df = df.copy()
    labels, confidence = model.predict(df[CLEAN_COL])
    df[SENTIMENT_COL] = labels
    df[CONFIDENCE_COL] = confidence
    return df
