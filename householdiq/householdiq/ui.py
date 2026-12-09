"""Small reusable UI building blocks (cards, headers, charts)."""

from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from . import config
from .explain import LOWERS, RAISES

BLUE = "#2563EB"
AMBER = "#D97706"


def page_header(title: str, description: str) -> None:
    st.markdown(
        f'<div class="main-heading">{escape(title)}</div>'
        f'<div class="section-description">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "", small: bool = False) -> None:
    size = ' style="font-size:22px;"' if small else ""
    st.markdown(
        '<div class="metric-card">'
        f'<div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value"{size}>{escape(value)}</div>'
        f'<div class="metric-note">{escape(note)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="info-card"><h4>{escape(title)}</h4><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def result_card(prediction: float, low: float, high: float) -> None:
    st.markdown(
        '<div class="result-card">'
        '<div class="result-label">Estimated annual household income</div>'
        f'<div class="result-value">{config.CURRENCY}{prediction:,.0f}</div>'
        '<div class="result-label">Likely range (80% prediction interval)</div>'
        f'<div class="result-range">{config.CURRENCY}{low:,.0f} &ndash; '
        f'{config.CURRENCY}{high:,.0f}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def disclaimer() -> None:
    st.info(config.DISCLAIMER)


def friendly_error(message: str) -> None:
    st.error(message, icon="⚠️")


def footer() -> None:
    st.markdown(
        f'<div class="app-footer">{config.APP_NAME} | Filipino Household Income '
        "Prediction System<br>Developed for academic purposes</div>",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------- charts
def effects_chart(effects: pd.DataFrame) -> alt.Chart:
    order = effects["Feature"].tolist()
    return (
        alt.Chart(effects)
        .mark_bar()
        .encode(
            x=alt.X("Effect (%):Q", title="Change in estimate (%)"),
            y=alt.Y("Feature:N", sort=order, title=None,
                    axis=alt.Axis(labelLimit=260)),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=[RAISES, LOWERS], range=[BLUE, AMBER]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=["Feature", "Your answer", "Effect (%)", "Direction"],
        )
        .properties(height=max(120, 34 * len(effects)))
    )


def comparison_table(df: pd.DataFrame, peso_cols=None, pct_cols=None) -> None:
    """Display a comparison table with friendly number formats."""
    peso_cols = peso_cols or []
    pct_cols = pct_cols or []
    styled = df.copy()
    for c in pct_cols:
        if c in styled.columns:
            styled[c] = styled[c].map(
                lambda v: f"{v:.4f}" if pd.notna(v) else "—"
            )
    for c in peso_cols:
        if c in styled.columns:
            styled[c] = styled[c].map(
                lambda v: f"{config.CURRENCY}{v:,.0f}" if pd.notna(v) else "—"
            )
    st.dataframe(styled, use_container_width=True, hide_index=True)


def feature_importance_chart(importance: dict) -> None:
    """Horizontal bar chart of the top 20 features."""
    if not importance:
        st.info("Feature importance data is not available.")
        return
    df = (
        pd.DataFrame(
            {"Feature": list(importance.keys()),
             "Importance": [float(v) for v in importance.values()]}
        )
        .sort_values("Importance", ascending=False)
        .head(20)
    )
    chart = (
        alt.Chart(df)
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X("Importance:Q", title="Importance"),
            y=alt.Y("Feature:N", sort="-x", title=None,
                    axis=alt.Axis(labelLimit=300)),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
        )
        .properties(height=max(200, 24 * len(df)))
    )
    st.altair_chart(chart, use_container_width=True)