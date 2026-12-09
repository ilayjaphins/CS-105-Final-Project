import streamlit as st

from .. import config
from ..loaders import load_csv
from ..ui import comparison_table, feature_importance_chart, metric_card, page_header


def render(assets) -> None:
    metadata = assets.metadata
    metrics = metadata.get("test_metrics", {})

    page_header(
        "Model Performance",
        "Evaluation results on held-out data and cross-validation folds.",
    )

    st.markdown(f"### {assets.model_name}")

    col1, col2, col3 = st.columns(3)
    with col1:
        r2 = metrics.get("R²")
        metric_card("R² Score", f"{float(r2):.4f}" if r2 is not None else "N/A",
                    "Closer to 1 is better")
    with col2:
        mae = metrics.get("MAE (PHP)")
        metric_card("Mean Absolute Error",
                    f"{config.CURRENCY}{mae:,.0f}" if mae is not None else "N/A",
                    "Average error per household")
    with col3:
        rmse = metrics.get("RMSE (PHP)")
        metric_card("Root Mean Squared Error",
                    f"{config.CURRENCY}{rmse:,.0f}" if rmse is not None else "N/A",
                    "Penalises larger errors")

    st.write("")
    st.markdown("### Model Comparison")
    test_df = load_csv(config.CSV_MODEL_COMPARISON)
    if not test_df.empty:
        test_df = test_df.reset_index()   # load_csv uses column 0 as the index; keep "Model" visible
    if test_df.empty:
        st.info("Model comparison data is not available.")
    else:
        comparison_table(
            test_df,
            peso_cols=[c for c in test_df.columns if "PHP" in c],
            pct_cols=[c for c in test_df.columns if "R²" in c],
        )

    st.write("")
    st.markdown("### Cross-Validation Results")
    cv_df = load_csv(config.CSV_CV_COMPARISON)
    if not cv_df.empty:
        cv_df = cv_df.reset_index()
    if cv_df.empty:
        st.info("Cross-validation results are not available.")
    else:
        comparison_table(
            cv_df,
            peso_cols=[c for c in cv_df.columns if "PHP" in c],
            pct_cols=[c for c in cv_df.columns if "R²" in c],
        )

    st.write("")
    st.markdown("### Important Prediction Features")
    feature_importance_chart(metadata.get("feature_importance", {}))