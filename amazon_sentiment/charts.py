"""Interactive Plotly charts used by the Streamlit app."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import ACCENT_COLOR, LABELS, MUTED_COLOR, RATING_COL, SENTIMENT_COL, SENTIMENT_COLORS

_FONT = dict(family="Inter, Segoe UI, sans-serif", size=13, color="#333333")


def _style(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16)),
        template="plotly_white",
        font=_FONT,
        height=height,
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def sentiment_donut(df: pd.DataFrame, title: str = "Predicted sentiment") -> go.Figure:
    counts = df[SENTIMENT_COL].value_counts().reindex(LABELS, fill_value=0)
    counts = counts[counts > 0]
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.6,
            sort=False,
            marker=dict(colors=[SENTIMENT_COLORS[s] for s in counts.index], line=dict(color="white", width=2)),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} reviews (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(text=f"<b>{len(df)}</b><br>reviews", showarrow=False, font=dict(size=15))
    return _style(fig, title).update_layout(showlegend=False)


def stars_by_sentiment(df: pd.DataFrame) -> go.Figure:
    """Stacked bars: for each star rating, what the text-based model thinks."""
    data = df.groupby([RATING_COL, SENTIMENT_COL]).size().reset_index(name="Reviews")
    data[RATING_COL] = data[RATING_COL].astype(int).astype(str) + "★"
    fig = px.bar(
        data,
        x=RATING_COL,
        y="Reviews",
        color=SENTIMENT_COL,
        category_orders={SENTIMENT_COL: LABELS, RATING_COL: [f"{i}★" for i in range(1, 6)]},
        color_discrete_map=SENTIMENT_COLORS,
        labels={RATING_COL: "Star rating", SENTIMENT_COL: "Text sentiment"},
    )
    fig.update_traces(marker_line_color="white", marker_line_width=1.5)
    return _style(fig, "Star rating vs. sentiment of the review text")


def confusion_heatmap(matrix: pd.DataFrame) -> go.Figure:
    row_share = matrix.div(matrix.sum(axis=1), axis=0).fillna(0)
    text = [[f"{matrix.iat[i, j]}<br>({row_share.iat[i, j]:.0%})" for j in range(3)] for i in range(3)]
    fig = go.Figure(
        go.Heatmap(
            z=row_share.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#f4f8fd"], [1, "#1757ac"]],
            showscale=False,
            hovertemplate="Actual %{y}, predicted %{x}: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title="Actual (from stars)")
    fig.update_xaxes(title="Predicted (from text)", side="bottom")
    return _style(fig, "Confusion matrix (row %)", height=360)


def aspect_chart(aspects: pd.DataFrame, title: str = "What customers talk about") -> go.Figure:
    """Diverging bars: negative mentions to the left, positive to the right."""
    data = aspects.sort_values("Mentions")
    fig = go.Figure()
    fig.add_bar(
        y=data["Aspect"],
        x=-data["Negative"],
        orientation="h",
        name="Negative",
        marker_color=SENTIMENT_COLORS["Negative"],
        customdata=data["Negative"],
        hovertemplate="%{y}: %{customdata} negative mentions<extra></extra>",
    )
    fig.add_bar(
        y=data["Aspect"],
        x=data["Positive"],
        orientation="h",
        name="Positive",
        marker_color=SENTIMENT_COLORS["Positive"],
        hovertemplate="%{y}: %{x} positive mentions<extra></extra>",
    )
    fig.update_layout(barmode="relative")
    fig.update_xaxes(title="Reviews mentioning the aspect (negative | positive)", tickformat="d")
    fig.add_vline(x=0, line_color="#999999", line_width=1)
    return _style(fig, title, height=max(320, 32 * len(data) + 120))


def product_map(summary: pd.DataFrame) -> go.Figure:
    """Each product placed by satisfaction (x) and review trust (y)."""
    fig = px.scatter(
        summary,
        x="Satisfaction",
        y="Trust",
        size="Reviews",
        hover_name="Product_Name",
        hover_data={"Reviews": True, "Avg_Stars": ":.2f", "Verdict": True, "Satisfaction": ":.0f", "Trust": ":.0f"},
        size_max=22,
    )
    fig.update_traces(marker=dict(color=ACCENT_COLOR, opacity=0.75, line=dict(color="white", width=1.5)))
    fig.add_hline(y=60, line_dash="dot", line_color=MUTED_COLOR, annotation_text="trust threshold")
    fig.add_vline(x=75, line_dash="dot", line_color=MUTED_COLOR, annotation_text="well reviewed")
    fig.update_xaxes(title="Satisfaction score (0-100)", range=[-5, 105], showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(title="Review trust score (0-100)", range=[0, 105])
    return _style(fig, "Products: satisfaction vs. review trust", height=440)


def risk_signals_chart(signals: pd.DataFrame) -> go.Figure:
    data = signals.sort_values("Reviews")
    fig = px.bar(data, x="Reviews", y="Signal", orientation="h", text="Reviews")
    fig.update_traces(marker_color=ACCENT_COLOR, textposition="outside", cliponaxis=False)
    fig.update_xaxes(title="Reviews flagged")
    fig.update_yaxes(title=None)
    return _style(fig, "Authenticity warning signs", height=300)


def model_comparison_chart(comparison: pd.DataFrame) -> go.Figure:
    data = comparison.sort_values("Macro F1")
    fig = px.bar(data, x="Macro F1", y="Model", orientation="h", text=data["Macro F1"].map("{:.2f}".format))
    colors = [ACCENT_COLOR if i == len(data) - 1 else MUTED_COLOR for i in range(len(data))]
    fig.update_traces(marker_color=colors, textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 1], title="Macro F1 (5-fold cross-validation)")
    fig.update_yaxes(title=None)
    return _style(fig, "Model comparison", height=300)


def top_terms_chart(terms: pd.DataFrame, sentiment: str, n: int = 12) -> go.Figure:
    data = terms[terms["Sentiment"] == sentiment].nsmallest(n, "Rank").sort_values("Weight")
    fig = px.bar(data, x="Weight", y="Term", orientation="h")
    fig.update_traces(marker_color=SENTIMENT_COLORS[sentiment])
    fig.update_xaxes(title="Model weight")
    fig.update_yaxes(title=None)
    return _style(fig, f"Words that push a review to {sentiment}", height=380)
