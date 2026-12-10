import streamlit as st

from .. import config
from ..ui import info_card, metric_card, page_header


def render(assets) -> None:
    metadata = assets.metadata
    metrics = metadata.get("test_metrics", {})

    page_header(
        "Household Income Dashboard",
        "Explore household income patterns and generate estimated incomes "
        "using machine learning.",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card(
            "Total Households",
            f"{metadata.get('n_households', 0):,}",
            "Households in the survey dataset",
        )
    with col2:
        metric_card("Selected Model", assets.model_name, "Best algorithm by CV", small=True)
    with col3:
        r2 = metrics.get("R²")
        metric_card(
            "Test R² Score",
            f"{float(r2):.4f}" if r2 is not None else "N/A",
            "Model performance on held-out data",
        )

    st.write("")
    st.markdown("### Welcome to HouseholdIQ")
    st.write(
        "This app estimates a Filipino household's annual income from its "
        "demographic, housing and asset characteristics. It is built on the "
        "Family Income and Expenditure Survey (FIES)."
    )

    st.write("")
    left, right = st.columns(2)
    with left:
        info_card(
            "📊 Income Prediction",
            "Enter household details to receive an estimate, a confidence range, "
            "and an explanation of the drivers.",
        )
    with right:
        info_card(
            "📈 Model Performance",
            "See how the selected model compares with baselines on held-out data "
            "and cross-validation.",
        )

    st.write("")
    
    # FIX: Use a callback to change the page safely
    def go_to_prediction():
        st.session_state["page"] = config.PAGE_PREDICT

    st.button("Start Income Prediction", use_container_width=False, on_click=go_to_prediction)
