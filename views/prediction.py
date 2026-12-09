import numpy as np
import streamlit as st

from .. import config
from ..loaders import load_csv
from ..predict import (
    PredictionError, build_frame, peso, predict_income, region_context, with_interval,
)
from ..ui import (
    disclaimer, effects_chart, friendly_error, page_header, result_card,
)
from ..validation import consistency_errors


def _group_features(specs):
    grouped_names = set()
    groups = []
    for group_name, members in config.FEATURE_GROUPS:
        present = [f for f in members if f in specs]
        grouped_names.update(present)
        groups.append((group_name, present))
    others = [f for f in specs if f not in grouped_names]
    if others:
        groups.append(("Other details", others))
    return groups


def _render_input(name, spec):
    if spec.kind == "constant":
        st.text_input(name, value=str(spec.default), disabled=True, help=spec.help)
        return spec.default
    if spec.kind == "binary":
        choice = st.selectbox(name, ["No", "Yes"], index=int(spec.default), help=spec.help)
        return int(choice == "Yes")
    if spec.kind == "integer":
        return st.number_input(
            name,
            min_value=int(spec.minimum),
            max_value=int(spec.maximum),
            value=int(spec.default),
            step=1,
            help=spec.help,
        )
    if spec.kind == "decimal":
        step = max(0.1, round((spec.maximum - spec.minimum) / 1000, 2))
        return st.number_input(
            name,
            min_value=float(spec.minimum),
            max_value=float(spec.maximum),
            value=float(spec.default),
            step=step,
            help=spec.help,
        )
    idx = spec.options.index(spec.default) if spec.default in spec.options else 0
    return st.selectbox(name, spec.options, index=idx, help=spec.help)


def _render_form(specs):
    values = {}
    for group_name, features in _group_features(specs):
        if not features:
            continue
        st.markdown(f"#### {group_name}")
        cols = st.columns(2)
        for i, name in enumerate(features):
            with cols[i % 2]:
                values[name] = _render_input(name, specs[name])
        st.write("")
    return values


def render(assets) -> None:
    page_header(
        "Income Prediction",
        "Provide household details to receive an estimated annual income.",
    )

    with st.form("single_prediction"):
        values = _render_form(assets.specs)
        st.write("")
        submitted = st.form_submit_button(
            "Generate Prediction", use_container_width=True
        )

    if submitted:
        errors = consistency_errors(values)
        if errors:
            for e in errors:
                friendly_error(e)
            return

        try:
            frame = build_frame(values, assets.feature_order)
            raw = predict_income(assets.model, frame)
            prediction = float(raw[0])
            low_arr, high_arr = with_interval(raw, assets.metadata)
            low, high = float(low_arr[0]), float(high_arr[0])
        except PredictionError as exc:
            friendly_error(str(exc))
            return
        except Exception:  # noqa: BLE001
            friendly_error("The model could not generate a prediction for these inputs.")
            return

        st.session_state["single_result"] = {
            "values": values,
            "frame": frame,
            "prediction": prediction,
            "low": low,
            "high": high,
        }

    result = st.session_state.get("single_result")
    if not result:
        return

    st.write("")
    st.markdown("### Prediction Result")
    result_card(result["prediction"], result["low"], result["high"])

    # Region context
    region = result["values"].get(config.COL_REGION, "")
    if isinstance(region, str):
        context = region_context(
            result["prediction"], region, load_csv(config.CSV_REGION_SUMMARY)
        )
        if context:
            st.info(context)

    # Per-prediction explanation
    st.write("")
    st.markdown("### What shaped this estimate")
    try:
        effects = assets.explainer.explain(result["frame"])
        if effects.empty:
            st.caption("No single factor had a large effect on this estimate.")
        else:
            st.altair_chart(effects_chart(effects), use_container_width=True)
            st.dataframe(effects, use_container_width=True, hide_index=True)
            st.caption(f"Explanation method: {assets.explainer.method}")
    except Exception:  # noqa: BLE001
        st.caption("Detailed explanation is unavailable for this model.")

    st.write("")
    disclaimer()

    if st.button("Clear Prediction"):
        del st.session_state["single_result"]
        st.rerun()


__all__ = ["render", "peso"]