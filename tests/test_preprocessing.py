import io

import pandas as pd
import pytest

from amazon_sentiment.config import CLEAN_COL, DATA_PATH, PRODUCT_COL, TRUE_SENTIMENT_COL, VERIFIED_COL
from amazon_sentiment.preprocessing import clean_text, has_ratings, is_verified, load_reviews, star_to_sentiment


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Works well. Verified Purchase.", True),
        ("works well verified purchase", True),
        ("Works well.", False),
        ("", False),
    ],
)
def test_is_verified(text, expected):
    assert is_verified(text) is expected


def test_clean_text_decodes_html_and_strips_marker():
    raw = "My 9&#34; tablet <br/>fits   great!  Verified Purchase."
    assert clean_text(raw) == 'My 9" tablet fits great!'


def test_clean_text_handles_none():
    assert clean_text(None) == ""


@pytest.mark.parametrize(
    "stars, label", [(1, "Negative"), (2, "Negative"), (3, "Neutral"), (4, "Positive"), (5, "Positive")]
)
def test_star_to_sentiment(stars, label):
    assert star_to_sentiment(stars) == label


def test_load_reviews_only_needs_review_column():
    csv = io.StringIO("Review\nGreat stuff\n\nNot good\n")
    df = load_reviews(csv)
    assert len(df) == 2
    assert (df[PRODUCT_COL] == "All reviews").all()
    assert not has_ratings(df)


def test_load_reviews_rejects_missing_review_column():
    with pytest.raises(ValueError, match="Review"):
        load_reviews(io.StringIO("Text,Stars\nhello,5\n"))


def test_invalid_ratings_become_missing():
    csv = io.StringIO("Review,Star_Rating\nok,9\nfine,abc\ngood,4\n")
    df = load_reviews(csv)
    assert df["Star_Rating"].isna().sum() == 2
    assert df[TRUE_SENTIMENT_COL].tolist()[-1] == "Positive"


def test_bundled_dataset_loads():
    df = load_reviews(DATA_PATH)
    assert len(df) > 900
    assert df[VERIFIED_COL].any() and not df[VERIFIED_COL].all()
    assert not df[CLEAN_COL].str.contains("Verified Purchase").any()
    assert set(df[TRUE_SENTIMENT_COL]) == {"Positive", "Neutral", "Negative"}
    assert pd.api.types.is_numeric_dtype(df["Star_Rating"])
