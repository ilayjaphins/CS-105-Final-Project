import pandas as pd
import streamlit as st

from .. import config
from ..predict import PredictionError, predict_income, with_interval
from ..ui import disclaimer, friendly_error, page_header
from ..validation import template_frame, validate_batch


def render(assets) -> None:
    page_header(
        "Batch Prediction",
        "Upload a CSV of households to estimate their annual incomes together.",
    )

    template = template_frame(assets.specs)
    st.download_button(
        "Download CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="householdiq_template.csv",
        mime="text/csv",
    )

    st.write("")
    uploaded = st.file_uploader("Upload CSV", type="csv")
    if uploaded is None:
        return

    try:
        raw = pd.read_csv(uploaded)
    except Exception:  # noqa: BLE001
        friendly_error("The uploaded file could not be read as a CSV.")
        return

    report = validate_batch(raw, assets.specs)
    for warning in report.warnings:
        st.warning(warning)

    if not report.ok:
        for error in report.errors:
            friendly_error(error)
        return

    try:
        frame = report.clean[assets.feature_order]
        predictions = predict_income(assets.model, frame)
        low, high = with_interval(predictions, assets.metadata)
    except PredictionError as exc:
        friendly_error(str(exc))
        return
    except Exception:  # noqa: BLE001
        friendly_error("The model could not generate predictions for this file.")
        return

    output = report.clean.copy()
    output["Estimated Income (PHP)"] = predictions.round(0).astype(int)
    output["Lower 80% (PHP)"] = low.round(0).astype(int)
    output["Upper 80% (PHP)"] = high.round(0).astype(int)

    st.write("")
    st.markdown(f"### Predictions for {len(output):,} households")
    st.dataframe(output.head(100), use_container_width=True)
    if len(output) > 100:
        st.caption(f"Showing first 100 of {len(output):,}. Download for the full file.")

    st.download_button(
        "Download predictions",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="householdiq_predictions.csv",
        mime="text/csv",
    )

    st.write("")
    disclaimer()