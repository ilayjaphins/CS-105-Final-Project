import streamlit as st

from .. import config
from ..ui import info_card, page_header


def render(assets) -> None:
    page_header(
        "About the Model",
        "Purpose, dataset, methodology and limitations.",
    )

    st.markdown("### Project Overview")
    st.write(
        "HouseholdIQ is a supervised regression model that estimates a "
        "Filipino household's annual income from demographic, housing and "
        "asset characteristics."
    )

    st.write("")
    st.markdown("### Dataset")
    col1, col2 = st.columns(2)
    with col1:
        info_card("Dataset", "Family Income and Expenditure Survey (FIES)")
    with col2:
        info_card("Target Variable", "Total Household Income (PHP per year)")

    st.write("")
    st.markdown("### Models Compared")
    for algorithm in (
        "Linear Regression (baseline)",
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
    ):
        st.markdown(f"- {algorithm}")

    st.write("")
    st.markdown("### Selected Model")
    st.success(
        f"{assets.model_name} was selected for the highest 5-fold cross-validated "
        "R² on the log-income scale (training data only) and then evaluated once "
        "on a held-out test set."
    )

    st.write("")
    st.markdown("### Technologies Used")
    st.write(
        "- Python\n- Streamlit\n- Pandas and NumPy\n- Scikit-learn\n"
        "- Joblib\n- Altair\n- SHAP (optional, for explanations)"
    )

    st.write("")
    st.markdown("### Limitations")
    st.warning(config.DISCLAIMER)