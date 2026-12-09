"""Cached loading of the model, metadata and supporting CSV files."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import joblib
import pandas as pd
import streamlit as st

from . import config
from .explain import Explainer
from .schema import ArtifactError, FeatureSpec, build_specs, resolve_feature_order

logger = logging.getLogger(__name__)


@dataclass
class Assets:
    model: object
    metadata: dict
    feature_order: list[str]
    specs: dict[str, FeatureSpec]
    explainer: Explainer

    @property
    def model_name(self) -> str:
        return self.metadata.get("best_model", "Gradient Boosting")


@st.cache_resource(show_spinner="Loading model...")
def load_assets() -> Assets:
    """Load everything the app needs. Raises ArtifactError with a clear message."""
    for path in (config.MODEL_PATH, config.METADATA_PATH):
        if not path.exists():
            raise ArtifactError(f"Required file not found: artifacts/{path.name}")

    try:
        metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
        model = joblib.load(config.MODEL_PATH)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Could not read model artifacts")
        trained_with = None
        try:
            trained_with = json.loads(config.METADATA_PATH.read_text()).get("sklearn_version")
        except Exception:  # noqa: BLE001
            pass
        hint = f" It was trained with scikit-learn {trained_with}." if trained_with else ""
        raise ArtifactError(
            "The saved model could not be opened. This usually means the installed "
            f"scikit-learn version differs from the one used for training.{hint}"
        ) from exc

    feature_order = resolve_feature_order(model, metadata)
    specs = build_specs(metadata, feature_order)
    explainer = Explainer(model, feature_order, specs)
    return Assets(model, metadata, feature_order, specs, explainer)


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    """Read an optional CSV from the artifacts folder; empty frame if absent."""
    path = config.ARTIFACT_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, index_col=0)
    except Exception:  # noqa: BLE001
        logger.exception("Could not read %s", filename)
        return pd.DataFrame()