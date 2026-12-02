import pytest

from amazon_sentiment.config import CONFIDENCE_COL, LABELS, SENTIMENT_COL
from amazon_sentiment.evaluation import compare_models, evaluation_report, out_of_fold_predictions
from amazon_sentiment.model import (
    BaselineSentimentModel,
    TransformerSentimentModel,
    add_predictions,
    load_or_train_baseline,
    parse_star_label,
)


def test_baseline_learns_obvious_sentiment(sample_reviews):
    model = BaselineSentimentModel.train(sample_reviews)
    labels, confidence = model.predict(["great value, love it", "terrible, broke and returned it"])
    assert labels == ["Positive", "Negative"]
    assert all(0 < c <= 1 for c in confidence)


def test_predict_empty_input(sample_reviews):
    model = BaselineSentimentModel.train(sample_reviews)
    assert model.predict([]) == ([], [])


def test_save_and_load_roundtrip(sample_reviews, tmp_path):
    path = tmp_path / "model.joblib"
    trained = load_or_train_baseline(sample_reviews, path)
    assert path.exists()
    loaded = load_or_train_baseline(sample_reviews, path)
    text = ["awful and defective"]
    assert trained.predict(text) == loaded.predict(text)


def test_top_terms_has_every_class(sample_reviews):
    terms = BaselineSentimentModel.train(sample_reviews).top_terms(n=3)
    assert set(terms["Sentiment"]) == set(LABELS)
    assert (terms.groupby("Sentiment").size() == 3).all()


def test_train_needs_two_classes(sample_reviews):
    with pytest.raises(ValueError):
        BaselineSentimentModel.train(sample_reviews[sample_reviews["Star_Rating"] == 5])


@pytest.mark.parametrize("label, stars", [("1 star", 1), ("4 stars", 4), ("5 stars", 5)])
def test_parse_star_label(label, stars):
    assert parse_star_label(label) == stars


def test_transformer_uses_label_not_confidence():
    """Regression test for the original bug: a confident 1-star prediction became 'Very Positive'."""

    def fake_classifier(texts, **kwargs):
        return [{"label": "1 star", "score": 0.97}, {"label": "5 stars", "score": 0.40}][: len(texts)]

    model = TransformerSentimentModel(classifier=fake_classifier)
    labels, scores = model.predict(["bad", "good"])
    assert labels == ["Negative", "Positive"]
    assert scores == [0.97, 0.40]


def test_add_predictions_adds_columns(sample_reviews):
    model = BaselineSentimentModel.train(sample_reviews)
    scored = add_predictions(sample_reviews, model)
    assert {SENTIMENT_COL, CONFIDENCE_COL} <= set(scored.columns)
    assert SENTIMENT_COL not in sample_reviews.columns  # input not mutated


def test_out_of_fold_predictions_cover_every_review(sample_reviews):
    scored = out_of_fold_predictions(sample_reviews, n_splits=3)
    assert scored[SENTIMENT_COL].notna().all()
    report = evaluation_report(scored)
    assert report["confusion_matrix"].to_numpy().sum() == len(sample_reviews)
    assert 0 <= report["metrics"]["Macro F1"] <= 1


def test_compare_models_ranks_by_macro_f1(sample_reviews):
    comparison = compare_models(sample_reviews, n_splits=3)
    assert len(comparison) == 4
    assert comparison["Macro F1"].is_monotonic_decreasing


def test_outdated_saved_model_is_retrained(sample_reviews, tmp_path):
    import joblib

    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": None, "sklearn_version": "0.0"}, path)
    model = load_or_train_baseline(sample_reviews, path)
    assert model.predict(["great"])[0]
    assert joblib.load(path)["sklearn_version"] != "0.0"
