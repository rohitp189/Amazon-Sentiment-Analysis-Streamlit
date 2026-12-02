"""Streamlit dashboard for Amazon review sentiment and authenticity analysis.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from amazon_sentiment import charts
from amazon_sentiment.aspects import ASPECT_KEYWORDS, aspect_sentiment, reviews_mentioning
from amazon_sentiment.authenticity import SIGNAL_WEIGHTS, signal_summary
from amazon_sentiment.config import (
    CONFIDENCE_COL,
    DATA_PATH,
    LABELS,
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    PRODUCT_COL,
    RATING_COL,
    REVIEW_COL,
    SENTIMENT_COL,
)
from amazon_sentiment.evaluation import compare_models, evaluation_report
from amazon_sentiment.insights import product_summary, satisfaction_score, star_display, trust_score, verdict
from amazon_sentiment.model import load_or_train_baseline, transformer_available
from amazon_sentiment.pipeline import BASELINE, TRANSFORMER, analyze
from amazon_sentiment.preprocessing import has_ratings, load_reviews

st.set_page_config(page_title="Amazon Review Insights", page_icon="🛒", layout="wide")

REVIEW_TABLE_COLUMNS = [REVIEW_COL, RATING_COL, SENTIMENT_COL, CONFIDENCE_COL, "Verified", "Risk_Level", "Risk_Reasons"]


# --------------------------------------------------------------------------- #
# Cached computation
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the transformer model (first run downloads ~670 MB)...")
def get_transformer():
    from amazon_sentiment.model import TransformerSentimentModel

    return TransformerSentimentModel()


@st.cache_data(show_spinner="Analysing reviews...")
def run_analysis(csv_bytes: bytes, engine: str) -> tuple[pd.DataFrame, str]:
    df = load_reviews(io.BytesIO(csv_bytes))
    model = get_transformer() if engine == TRANSFORMER else None
    result = analyze(df, engine=engine, model=model)
    return result.reviews, result.method


@st.cache_data(show_spinner="Comparing models with cross-validation...")
def run_model_comparison(csv_bytes: bytes) -> pd.DataFrame:
    return compare_models(load_reviews(io.BytesIO(csv_bytes)))


@st.cache_resource(show_spinner="Training the sentiment model...")
def get_baseline_model():
    return load_or_train_baseline(load_reviews(DATA_PATH))


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
def show_verdict(n_reviews: int, satisfaction: float, trust: float) -> None:
    result = verdict(n_reviews, satisfaction, trust)
    alert = {"success": st.success, "warning": st.warning, "error": st.error}[result.level]
    alert(f"**{result.label}.** {result.explanation}")


def review_table(df: pd.DataFrame, height: int = 400) -> None:
    columns = [c for c in REVIEW_TABLE_COLUMNS if c in df.columns]
    st.dataframe(
        df[columns],
        hide_index=True,
        width="stretch",
        height=height,
        column_config={
            REVIEW_COL: st.column_config.TextColumn("Review", width="large"),
            RATING_COL: st.column_config.NumberColumn("Stars", format="%d ★"),
            CONFIDENCE_COL: st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
            "Verified": st.column_config.CheckboxColumn("Verified"),
            "Risk_Level": "Risk",
            "Risk_Reasons": "Warning signs",
        },
    )


def download_button(df: pd.DataFrame, label: str, file_name: str) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=file_name, mime="text/csv")


# --------------------------------------------------------------------------- #
# Sidebar: data and model choice
# --------------------------------------------------------------------------- #
def sidebar() -> tuple[bytes | None, str, str]:
    with st.sidebar:
        st.header("Data")
        source = st.radio("Reviews to analyse", ["Sample dataset", "Upload my own CSV"], label_visibility="collapsed")
        if source == "Sample dataset":
            csv_bytes, name = DATA_PATH.read_bytes(), DATA_PATH.name
            st.caption("997 Amazon reviews across 79 products.")
        else:
            upload = st.file_uploader("CSV file", type="csv")
            csv_bytes, name = (upload.getvalue(), upload.name) if upload else (None, "")
            st.caption(
                f"Needs a **{REVIEW_COL}** column. **{PRODUCT_COL}** and **{RATING_COL}** (1-5) are optional "
                "but unlock per-product views and accuracy checks."
            )

        st.header("Model")
        has_transformer = transformer_available()
        engine_label = st.radio(
            "Sentiment engine",
            ["TF-IDF + Logistic Regression", "BERT transformer"],
            captions=[
                "Fast, trained on this data",
                "Pretrained, needs extra install" if not has_transformer else "Slower, pretrained",
            ],
            label_visibility="collapsed",
        )
        engine = TRANSFORMER if engine_label.startswith("BERT") else BASELINE
        if engine == TRANSFORMER and not has_transformer:
            st.warning("Install the extra packages first:\n\n`pip install -r requirements-transformer.txt`")
            engine = BASELINE
    return csv_bytes, name, engine


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def overview_tab(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    rated = has_ratings(df)
    cols = st.columns(5)
    cols[0].metric("Reviews", f"{len(df):,}", border=True)
    cols[1].metric("Products", df[PRODUCT_COL].nunique(), border=True)
    cols[2].metric("Average rating", f"{df[RATING_COL].mean():.2f} ★" if rated else "n/a", border=True)
    cols[3].metric("Positive text", f"{(df[SENTIMENT_COL] == POSITIVE).mean():.0%}", border=True)
    cols[4].metric("Verified purchases", f"{df['Verified'].mean():.0%}", border=True)

    left, right = st.columns([2, 3])
    left.plotly_chart(charts.sentiment_donut(df), width="stretch")
    if rated:
        right.plotly_chart(charts.stars_by_sentiment(df), width="stretch")
    else:
        right.plotly_chart(charts.risk_signals_chart(signal_summary(df)), width="stretch")

    aspects = aspect_sentiment(df, min_mentions=3)
    if not aspects.empty:
        st.plotly_chart(charts.aspect_chart(aspects), width="stretch")

    if df[PRODUCT_COL].nunique() > 1:
        st.plotly_chart(charts.product_map(summary), width="stretch")
        st.caption("Bubble size = number of reviews. Hover a bubble for details.")

    st.subheader("Product leaderboard")
    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
        column_config={
            PRODUCT_COL: "Product",
            "Avg_Stars": st.column_config.NumberColumn("Avg ★", format="%.2f"),
            "Positive_%": st.column_config.NumberColumn("Positive", format="%.0f%%"),
            "Neutral_%": st.column_config.NumberColumn("Neutral", format="%.0f%%"),
            "Negative_%": st.column_config.NumberColumn("Negative", format="%.0f%%"),
            "Verified_%": st.column_config.NumberColumn("Verified", format="%.0f%%"),
            "High_Risk_%": st.column_config.NumberColumn("High risk", format="%.0f%%"),
            "Satisfaction": st.column_config.ProgressColumn("Satisfaction", min_value=0, max_value=100, format="%.0f"),
            "Trust": st.column_config.ProgressColumn("Review trust", min_value=0, max_value=100, format="%.0f"),
        },
    )
    download_button(summary, "Download product summary (CSV)", "product_summary.csv")


def product_tab(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    product = st.selectbox("Product", summary[PRODUCT_COL], help="Sorted by satisfaction score, best first.")
    reviews = df[df[PRODUCT_COL] == product]
    satisfaction = satisfaction_score(reviews[SENTIMENT_COL])
    trust = trust_score(reviews["Risk_Score"])

    show_verdict(len(reviews), satisfaction, trust)
    cols = st.columns(5)
    avg = reviews[RATING_COL].mean() if has_ratings(reviews) else float("nan")
    cols[0].metric("Average rating", "n/a" if pd.isna(avg) else f"{avg:.2f} / 5", border=True, help=star_display(avg))
    cols[1].metric(
        "Satisfaction", f"{satisfaction:.0f} / 100", border=True, help="Positive = 100, Neutral = 50, Negative = 0"
    )
    cols[2].metric("Review trust", f"{trust:.0f} / 100", border=True, help="100 minus the average risk score")
    cols[3].metric("Reviews", len(reviews), border=True)
    cols[4].metric("Verified", f"{reviews['Verified'].mean():.0%}", border=True)

    left, right = st.columns([2, 3])
    left.plotly_chart(charts.sentiment_donut(reviews, "Sentiment for this product"), width="stretch")
    aspects = aspect_sentiment(reviews)
    if aspects.empty:
        right.info("No product aspects (price, battery, quality, ...) are mentioned in these reviews.")
    else:
        right.plotly_chart(charts.aspect_chart(aspects, "Aspects mentioned"), width="stretch")

    st.subheader("Read the reviews")
    f1, f2 = st.columns(2)
    sentiments = f1.multiselect("Sentiment", LABELS, default=LABELS)
    aspect = f2.selectbox("Mentions aspect", ["Any"] + list(ASPECT_KEYWORDS))
    filtered = reviews[reviews[SENTIMENT_COL].isin(sentiments)]
    if aspect != "Any":
        filtered = reviews_mentioning(filtered, aspect)
    st.caption(f"Showing {len(filtered)} of {len(reviews)} reviews")
    review_table(filtered)


def authenticity_tab(df: pd.DataFrame) -> None:
    st.markdown(
        "The data has no ground-truth label for fake reviews, so instead of claiming to *detect* fakes, "
        "each review gets a **risk score (0-100)** from transparent warning signs."
    )
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.risk_signals_chart(signal_summary(df)), width="stretch")
    right.markdown("**How the risk score is built**")
    right.dataframe(
        pd.DataFrame({"Warning sign": list(SIGNAL_WEIGHTS), "Points": list(SIGNAL_WEIGHTS.values())}),
        hide_index=True,
        width="stretch",
    )
    right.caption("Low < 30 ≤ Medium < 60 ≤ High. 'Rating mismatch' needs star ratings.")

    levels = st.segmented_control(
        "Risk level", ["High", "Medium", "Low"], selection_mode="multi", default=["High", "Medium"]
    )
    flagged = df[df["Risk_Level"].isin(levels or [])].sort_values("Risk_Score", ascending=False)
    st.caption(f"{len(flagged)} reviews")
    review_table(flagged)
    download_button(flagged, "Download flagged reviews (CSV)", "flagged_reviews.csv")


def model_tab(df: pd.DataFrame, csv_bytes: bytes, method: str) -> None:
    st.markdown(f"**Predictions in this session:** {method}.")
    if not has_ratings(df):
        st.info(f"Add a **{RATING_COL}** column to your CSV to measure how accurate the model is.")
        return

    report = evaluation_report(df)
    m = report["metrics"]
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{m['Accuracy']:.1%}", border=True)
    cols[1].metric("Balanced accuracy", f"{m['Balanced accuracy']:.1%}", border=True)
    cols[2].metric("Macro F1", f"{m['Macro F1']:.2f}", border=True)
    cols[3].metric("Negative recall", f"{m['Negative recall']:.0%}", border=True)
    st.caption(
        "Ground truth comes from the star rating (1-2 Negative, 3 Neutral, 4-5 Positive). "
        "77% of reviews are positive, so accuracy alone flatters a model; macro F1 treats all three classes equally."
    )

    left, right = st.columns(2)
    left.plotly_chart(charts.confusion_heatmap(report["confusion_matrix"]), width="stretch")
    right.dataframe(
        report["per_class"].style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}"}),
        width="stretch",
    )

    if st.toggle("Compare with other models (takes a few seconds)"):
        st.plotly_chart(charts.model_comparison_chart(run_model_comparison(csv_bytes)), width="stretch")

    terms = get_baseline_model().top_terms()
    left, right = st.columns(2)
    left.plotly_chart(charts.top_terms_chart(terms, NEGATIVE), width="stretch")
    right.plotly_chart(charts.top_terms_chart(terms, POSITIVE), width="stretch")


def about_tab() -> None:
    st.markdown(
        f"""
### How it works
1. **Clean** - decode HTML entities, strip tags and the "Verified Purchase" marker.
2. **Predict sentiment** - a TF-IDF + logistic regression model trained on the star ratings
   (or, optionally, a pretrained BERT model) labels each review {NEGATIVE}, {NEUTRAL} or {POSITIVE}.
   Each review is scored by a model that never saw it during training (5-fold cross-validation).
3. **Flag risky reviews** - unverified purchase, star rating that contradicts the text, duplicate text,
   very short or shouting reviews add up to a 0-100 risk score.
4. **Aspects** - a keyword lexicon finds what each review talks about (price, battery, quality, ...).
5. **Summarise** - per product: a *satisfaction* score from the text and a *review trust* score
   from the warning signs, kept separate on purpose.

### Limitations
- In the sample dataset, product names appear to be randomly assigned (a "MacBook" review talks about
  an e-reader), so per-product results are a demonstration of the method rather than real product insight.
- Risk scores are heuristics, not proof that a review is fake.
- The sample is small (997 reviews) and only 94 are 3-star, so neutral reviews are hard to learn.
"""
    )


# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("🛒 Amazon Review Insights")
    st.caption("Sentiment, product aspects and review authenticity from Amazon customer reviews.")

    csv_bytes, name, engine = sidebar()
    if csv_bytes is None:
        st.info("Upload a CSV in the sidebar to begin, or switch back to the sample dataset.")
        about_tab()
        return

    try:
        df, method = run_analysis(csv_bytes, engine)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not analyse **{name}**: {exc}")
        return

    summary = product_summary(df)
    tabs = st.tabs(["📊 Overview", "🔎 Product explorer", "🕵️ Review authenticity", "🎯 Model performance", "ℹ️ About"])
    with tabs[0]:
        overview_tab(df, summary)
    with tabs[1]:
        product_tab(df, summary)
    with tabs[2]:
        authenticity_tab(df)
    with tabs[3]:
        model_tab(df, csv_bytes, method)
    with tabs[4]:
        about_tab()

    with st.sidebar:
        st.divider()
        download_button(df, "Download all scored reviews (CSV)", "scored_reviews.csv")


if __name__ == "__main__":
    main()
