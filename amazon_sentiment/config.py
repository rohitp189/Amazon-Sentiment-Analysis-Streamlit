"""Project-wide constants: paths, column names and sentiment labels."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "amazon_reviews.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_baseline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Input columns
REVIEW_COL = "Review"
PRODUCT_COL = "Product_Name"
RATING_COL = "Star_Rating"

# Columns added by the pipeline
CLEAN_COL = "Clean_Review"
VERIFIED_COL = "Verified"
SENTIMENT_COL = "Sentiment"
CONFIDENCE_COL = "Confidence"
TRUE_SENTIMENT_COL = "Rating_Sentiment"

POSITIVE, NEUTRAL, NEGATIVE = "Positive", "Neutral", "Negative"
LABELS = [NEGATIVE, NEUTRAL, POSITIVE]

# Sentiment is a diverging scale: red (negative) <-> gray (neutral) <-> blue (positive).
# Used by every chart so the same sentiment always has the same colour.
SENTIMENT_COLORS = {
    NEGATIVE: "#ec4647",
    NEUTRAL: "#a3a3a3",
    POSITIVE: "#257de0",
}
ACCENT_COLOR = "#257de0"
MUTED_COLOR = "#a3a3a3"

RANDOM_STATE = 42
