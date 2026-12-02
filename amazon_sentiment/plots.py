"""Static Matplotlib figures for the notebook and README.

The app uses interactive Plotly charts (``charts.py``). These static versions
exist because GitHub renders PNGs and Matplotlib notebook output, but not
Plotly output.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ACCENT_COLOR, LABELS, MUTED_COLOR, RATING_COL, SENTIMENT_COL, SENTIMENT_COLORS


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#999999",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#eeeeee",
            "legend.frameon": False,
        }
    )


def rating_distribution(df: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    counts = df[RATING_COL].value_counts().sort_index()
    colors = [SENTIMENT_COLORS[LABELS[0]]] * 2 + [SENTIMENT_COLORS[LABELS[1]]] + [SENTIMENT_COLORS[LABELS[2]]] * 2
    bars = ax.bar([f"{int(s)}★" for s in counts.index], counts.values, color=colors[: len(counts)], width=0.65)
    ax.bar_label(bars, labels=[f"{v}\n({v / counts.sum():.0%})" for v in counts.values], fontsize=8, padding=2)
    ax.set_title("Star ratings are heavily skewed to 5★")
    ax.set_ylabel("Reviews")
    ax.set_ylim(0, counts.max() * 1.25)
    return ax


def review_length_by_rating(df: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    groups = [df.loc[df[RATING_COL] == s, "Word_Count"] for s in range(1, 6)]
    ax.boxplot(groups, showfliers=False, widths=0.55, medianprops=dict(color=ACCENT_COLOR, linewidth=2))
    ax.set_xticks(range(1, 6), [f"{s}★" for s in range(1, 6)])
    ax.set_title("Unhappy customers write longer reviews")
    ax.set_ylabel("Words per review")
    return ax


def verified_share_by_rating(df: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    share = df.groupby(RATING_COL)["Verified"].mean().mul(100)
    bars = ax.bar([f"{int(s)}★" for s in share.index], share.values, color=ACCENT_COLOR, width=0.65)
    ax.bar_label(bars, fmt="%.0f%%", fontsize=8, padding=2)
    ax.set_ylim(0, 100)
    ax.set_title("Verified purchases by star rating")
    ax.set_ylabel("% verified")
    return ax


def model_comparison(comparison: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(7, 3))[1]
    data = comparison.sort_values("Macro F1")
    colors = [MUTED_COLOR] * (len(data) - 1) + [ACCENT_COLOR]
    bars = ax.barh(data["Model"], data["Macro F1"], color=colors, height=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title("Macro F1, 5-fold cross-validation (higher is better)")
    return ax


def confusion(matrix: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(4.8, 4))[1]
    share = matrix.div(matrix.sum(axis=1), axis=0).values
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix.iat[i, j]}\n{share[i, j]:.0%}",
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.55 else "#222222",
                fontsize=9,
            )
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xlabel("Predicted from text")
    ax.set_ylabel("Actual (from stars)")
    ax.grid(False)
    ax.set_title("Confusion matrix (row %)")
    return ax


def aspects(aspect_df: pd.DataFrame, ax=None):
    data = aspect_df.sort_values("Mentions")
    ax = ax or plt.subplots(figsize=(7, 0.35 * len(data) + 1.2))[1]
    y = np.arange(len(data))
    ax.barh(y, -data["Negative"], color=SENTIMENT_COLORS["Negative"], height=0.65, label="Negative")
    ax.barh(y, data["Positive"], color=SENTIMENT_COLORS["Positive"], height=0.65, label="Positive")
    ax.set_yticks(y, data["Aspect"])
    ax.axvline(0, color="#999999", linewidth=0.8)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks, [f"{abs(int(t))}" for t in ticks])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Reviews mentioning the aspect  (negative ◀ | ▶ positive)")
    ax.legend(loc="lower right")
    ax.set_title("What customers praise and complain about")
    return ax


def top_terms(terms: pd.DataFrame, n: int = 10):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, label in zip(axes, [LABELS[0], LABELS[2]], strict=True):
        data = terms[terms["Sentiment"] == label].nsmallest(n, "Rank").sort_values("Weight")
        ax.barh(data["Term"], data["Weight"], color=SENTIMENT_COLORS[label], height=0.65)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_title(f"Strongest {label.lower()} words")
        ax.set_xlabel("Model weight")
    fig.tight_layout()
    return fig


def sentiment_vs_rating(df: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    table = pd.crosstab(df[RATING_COL], df[SENTIMENT_COL], normalize="index").reindex(columns=LABELS, fill_value=0)
    bottom = np.zeros(len(table))
    labels = [f"{int(s)}★" for s in table.index]
    for label in LABELS:
        ax.bar(
            labels,
            table[label] * 100,
            bottom=bottom,
            color=SENTIMENT_COLORS[label],
            width=0.65,
            label=label,
            edgecolor="white",
            linewidth=1,
        )
        bottom += table[label].values * 100
    ax.set_ylabel("% of reviews")
    ax.set_ylim(0, 100)
    ax.legend(title="Text sentiment", bbox_to_anchor=(1.0, 1.0), loc="upper left")
    ax.set_title("What the text says at each star rating")
    return ax
