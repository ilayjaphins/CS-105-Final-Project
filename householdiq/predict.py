"""Prediction helpers: build the model input, predict, add the 80% range."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


class PredictionError(RuntimeError):
    """The model returned something unusable."""


def build_frame(values: dict, feature_order: list[str]) -> pd.DataFrame:
    """One-row frame with columns in the exact order used for training."""
    return pd.DataFrame([[values[f] for f in feature_order]], columns=feature_order)


def predict_income(model, frame: pd.DataFrame) -> np.ndarray:
    """Predict annual income in pesos; never negative."""
    predictions = np.asarray(model.predict(frame), dtype=float)
    if not np.all(np.isfinite(predictions)):
        raise PredictionError("The model returned an invalid prediction.")
    return np.clip(predictions, 0, None)


def interval_multipliers(metadata: dict) -> tuple[float, float]:
    raw = metadata.get("interval_80_multiplier", config.DEFAULT_INTERVAL)
    try:
        low, high = float(raw[0]), float(raw[1])
    except (TypeError, ValueError, IndexError):
        low, high = config.DEFAULT_INTERVAL
    return low, high


def with_interval(predictions: np.ndarray, metadata: dict):
    low, high = interval_multipliers(metadata)
    return predictions * low, predictions * high


def peso(value: float, decimals: int = 0) -> str:
    return f"{config.CURRENCY}{value:,.{decimals}f}"


def region_context(prediction: float, region: str, region_summary: pd.DataFrame):
    """Compare an estimate with the median household income of its region."""
    if region_summary.empty or region not in region_summary.index:
        return None
    for column in ("50%", "median"):
        if column in region_summary.columns:
            median = float(region_summary.loc[region, column])
            break
    else:
        return None
    if median <= 0:
        return None
    diff = (prediction / median - 1) * 100
    if abs(diff) < 3:
        relation = "about the same as"
    else:
        relation = f"{abs(diff):.0f}% {'above' if diff > 0 else 'below'}"
    return (
        f"That is {relation} the typical (median) household income in {region}, "
        f"which is {peso(median)} per year in the survey data."
    )