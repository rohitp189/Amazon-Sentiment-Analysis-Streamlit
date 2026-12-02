import pandas as pd
import pytest

from amazon_sentiment.preprocessing import prepare_reviews

POSITIVE_TEXTS = [
    "Great product, works perfectly and the price was a great deal",
    "Love it, easy to set up and the battery lasts all day",
    "Excellent quality, very happy with this purchase",
    "Fantastic screen and fast performance, highly recommend",
    "Perfect fit, sturdy build and great value for money",
    "Works great, love the sound and the compact size",
]
NEGATIVE_TEXTS = [
    "Terrible, broke after two days and customer service never replied",
    "Awful quality, stopped working and I returned it for a refund",
    "Do not buy, the battery died and the screen is broken",
    "Very disappointed, cheaply made plastic and it is slow",
    "Worst purchase ever, defective and the support was useless",
    "Broken on arrival, terrible packaging, waste of money",
]
NEUTRAL_TEXTS = [
    "It is okay, does the job but nothing special about it",
    "Average product, some good points and some bad points",
    "Fine for the price, not great, not terrible either",
    "Decent enough, the size is a bit odd but it works",
    "Mixed feelings, it works but setup was confusing at first",
    "Acceptable, it is what you would expect, nothing more",
]


@pytest.fixture
def sample_reviews() -> pd.DataFrame:
    rows = (
        [(t, "Widget A", 5) for t in POSITIVE_TEXTS]
        + [(t, "Widget B", 1) for t in NEGATIVE_TEXTS]
        + [(t, "Widget A" if i % 2 else "Widget B", 3) for i, t in enumerate(NEUTRAL_TEXTS)]
    )
    df = pd.DataFrame(rows, columns=["Review", "Product_Name", "Star_Rating"])
    df.loc[::2, "Review"] = df.loc[::2, "Review"] + ". Verified Purchase."
    return prepare_reviews(df)
