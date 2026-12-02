import pandas as pd
import pytest

from amazon_sentiment.aspects import aspect_sentiment, mentioned_aspects, reviews_mentioning
from amazon_sentiment.authenticity import add_risk_signals, is_shouting, risk_level, signal_summary
from amazon_sentiment.insights import product_summary, satisfaction_score, star_display, trust_score, verdict
from amazon_sentiment.pipeline import analyze
from amazon_sentiment.preprocessing import prepare_reviews


def scored(rows):
    """Build a prepared frame with given (review, stars, predicted sentiment) rows."""
    df = prepare_reviews(pd.DataFrame(rows, columns=["Review", "Star_Rating", "Sentiment"]))
    df["Confidence"] = 0.9
    return df


# --- authenticity ---------------------------------------------------------- #
def test_rating_mismatch_flags_contradictions():
    df = add_risk_signals(
        scored(
            [
                ("Broke after one day, total junk, returned it. Verified Purchase.", 5, "Negative"),
                ("Fantastic, does everything I hoped and more. Verified Purchase.", 5, "Positive"),
                ("Love it, best purchase of the year, works perfectly. Verified Purchase.", 1, "Positive"),
            ]
        )
    )
    assert df["Rating mismatch"].tolist() == [True, False, True]


def test_duplicates_and_short_reviews_are_flagged():
    df = add_risk_signals(
        scored(
            [
                ("Great product!", 5, "Positive"),
                ("great product", 5, "Positive"),
                ("A long and specific review about how the hinge feels after a month of use.", 4, "Positive"),
            ]
        )
    )
    assert df["Duplicate text"].tolist() == [True, True, False]
    assert df["Very short"].tolist() == [True, True, False]


def test_risk_score_adds_weights_and_levels():
    df = add_risk_signals(scored([("BEST THING EVER!!!", 1, "Positive")]))
    row = df.iloc[0]
    # unverified 25 + mismatch 30 + short 15 + shouting 10
    assert row["Risk_Score"] == 80
    assert row["Risk_Level"] == "High"
    assert "Shouting" in row["Risk_Reasons"]


@pytest.mark.parametrize("score, level", [(0, "Low"), (29, "Low"), (30, "Medium"), (59, "Medium"), (60, "High")])
def test_risk_level_thresholds(score, level):
    assert risk_level(score) == level


def test_is_shouting():
    assert is_shouting("THIS IS THE WORST CHARGER I HAVE EVER OWNED")
    assert is_shouting("amazing!!!")
    assert not is_shouting("A calm review. It is OK!")


def test_signal_summary_counts():
    df = add_risk_signals(scored([("ok", 3, "Neutral"), ("fine thanks. Verified Purchase.", 3, "Neutral")]))
    summary = signal_summary(df).set_index("Signal")
    assert summary.loc["Unverified", "Reviews"] == 1


# --- aspects --------------------------------------------------------------- #
def test_mentioned_aspects_uses_word_boundaries():
    assert mentioned_aspects("The battery is great value") == ["Price & value", "Battery"]
    assert mentioned_aspects("Priceless memories") == []


def test_aspect_sentiment_counts_and_net_score():
    df = scored(
        [
            ("Battery lasts forever", 5, "Positive"),
            ("Battery died fast", 1, "Negative"),
            ("The battery is good", 5, "Positive"),
            ("Nice color", 5, "Positive"),
        ]
    )
    aspects = aspect_sentiment(df).set_index("Aspect")
    assert aspects.loc["Battery", "Mentions"] == 3
    assert aspects.loc["Battery", "Net_Score"] == pytest.approx(33.3)
    assert len(reviews_mentioning(df, "Battery", "Negative")) == 1


# --- insights -------------------------------------------------------------- #
def test_scores():
    assert satisfaction_score(pd.Series(["Positive", "Negative", "Neutral", "Positive"])) == 62.5
    assert trust_score(pd.Series([0, 50])) == 75.0


@pytest.mark.parametrize(
    "n, satisfaction, trust, label",
    [
        (3, 100, 100, "Not enough reviews"),
        (20, 90, 40, "Reviews look unreliable"),
        (20, 90, 90, "Well reviewed"),
        (20, 60, 90, "Mixed reviews"),
        (20, 20, 90, "Poorly reviewed"),
    ],
)
def test_verdict(n, satisfaction, trust, label):
    assert verdict(n, satisfaction, trust).label == label


def test_star_display():
    assert star_display(3.6) == "★★★★☆"
    assert star_display(float("nan")) == "n/a"


# --- end to end ------------------------------------------------------------ #
def test_analyze_end_to_end(sample_reviews):
    result = analyze(sample_reviews)
    reviews = result.reviews
    assert "out-of-fold" in result.method
    assert {"Sentiment", "Risk_Score", "Risk_Level"} <= set(reviews.columns)

    summary = product_summary(reviews)
    assert set(summary["Product_Name"]) == {"Widget A", "Widget B"}
    assert summary["Reviews"].sum() == len(sample_reviews)
    assert summary["Satisfaction"].between(0, 100).all()


def test_analyze_without_ratings_uses_bundled_model(sample_reviews, tmp_path, monkeypatch):
    import amazon_sentiment.model as model_module

    monkeypatch.setattr(model_module, "MODEL_PATH", tmp_path / "model.joblib")
    unrated = prepare_reviews(
        pd.DataFrame(
            {"Review": ["Love it, works great", "Terrible, it stopped working and I am returning it. Do not buy."]}
        )
    )
    result = analyze(unrated)
    assert "bundled" in result.method
    assert result.reviews["Sentiment"].tolist() == ["Positive", "Negative"]
