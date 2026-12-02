"""Train the sentiment model, evaluate it and export report figures.

Usage (from the project folder):

    python -m amazon_sentiment.train

Outputs:
    models/sentiment_baseline.joblib   trained model used by the app
    reports/metrics.json               cross-validated metrics
    reports/figures/*.png              charts used in the README
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import plots  # noqa: E402
from .aspects import aspect_sentiment  # noqa: E402
from .authenticity import signal_summary  # noqa: E402
from .config import DATA_PATH, FIGURES_DIR, MODEL_PATH, REPORTS_DIR  # noqa: E402
from .evaluation import compare_models, evaluation_report  # noqa: E402
from .insights import product_summary  # noqa: E402
from .model import BaselineSentimentModel  # noqa: E402
from .pipeline import analyze  # noqa: E402
from .preprocessing import load_reviews  # noqa: E402


def save(fig, name: str) -> None:
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(FIGURES_DIR.parent.parent)}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.apply_style()

    print(f"Loading {DATA_PATH.name} ...")
    df = load_reviews(DATA_PATH)
    print(f"  {len(df)} reviews, {df['Product_Name'].nunique()} products")

    print("Comparing models with 5-fold cross-validation ...")
    comparison = compare_models(df)
    print(comparison.round(3).to_string(index=False))

    print("Scoring every review with out-of-fold predictions ...")
    reviews = analyze(df).reviews
    report = evaluation_report(reviews)
    print(report["per_class"].round(3).to_string())

    print("Training the final model on all reviews ...")
    model = BaselineSentimentModel.train(df)
    model.save(MODEL_PATH)
    print(f"  saved {MODEL_PATH.relative_to(MODEL_PATH.parent.parent)}")

    metrics = {
        "dataset": {"reviews": len(df), "products": int(df["Product_Name"].nunique())},
        "model": BaselineSentimentModel.name,
        "cross_validation": {k: round(float(v), 4) for k, v in report["metrics"].items()},
        "per_class": report["per_class"].round(4).to_dict(orient="index"),
        "model_comparison": comparison.round(4).to_dict(orient="records"),
        "authenticity_signals": signal_summary(reviews).round(4).to_dict(orient="records"),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("  saved reports/metrics.json")

    print("Exporting figures ...")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    plots.rating_distribution(df, axes[0])
    plots.review_length_by_rating(df, axes[1])
    fig.tight_layout()
    save(fig, "eda_overview.png")

    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    plots.model_comparison(comparison, ax)
    save(fig, "model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    plots.confusion(report["confusion_matrix"], axes[0])
    plots.sentiment_vs_rating(reviews, axes[1])
    fig.tight_layout()
    save(fig, "model_evaluation.png")

    fig = plt.figure(figsize=(7.5, 5))
    plots.aspects(aspect_sentiment(reviews), fig.gca())
    save(fig, "aspects.png")

    save(plots.top_terms(model.top_terms()), "top_terms.png")

    summary = product_summary(reviews)
    print(f"\nVerdicts across {len(summary)} products:")
    print(summary["Verdict"].value_counts().to_string())
    print("\nDone. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
