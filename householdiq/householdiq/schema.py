"""Input schema: turns metadata.json into typed feature specifications."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import config


class ArtifactError(RuntimeError):
    """Raised when the saved model or metadata is missing or inconsistent."""


@dataclass(frozen=True)
class FeatureSpec:
    """Everything the UI and validators need to know about one input."""

    name: str
    kind: str  # "binary" | "integer" | "decimal" | "constant" | "categorical"
    default: object
    minimum: float | None = None
    maximum: float | None = None
    options: list[str] = field(default_factory=list)

    @property
    def help(self) -> str:
        text = config.FEATURE_HELP.get(self.name, "")
        if self.kind in ("integer", "decimal"):
            rng = f"Allowed range: {self.minimum:,.0f} to {self.maximum:,.0f}."
            text = f"{text} {rng}".strip()
        return text

    @property
    def is_numeric(self) -> bool:
        return self.kind != "categorical"


def resolve_feature_order(model, metadata: dict) -> list[str]:
    """Column order the model was trained with."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        names = getattr(getattr(model, "regressor_", None), "feature_names_in_", None)
    if names is not None:
        return [str(n) for n in names]
    return list(metadata["numeric_features"]) + list(metadata["categorical_features"])


def _finite(value, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


def _numeric_spec(name: str, details: dict) -> FeatureSpec:
    lo = _finite(details.get("min"), 0.0)
    hi = _finite(details.get("max"), 100.0)
    hi = max(hi, lo)
    default = min(max(_finite(details.get("median"), lo), lo), hi)

    if name in config.YES_NO_FEATURES:
        kind = "binary"
    elif lo == hi:
        kind = "constant"
    elif float(lo).is_integer() and float(hi).is_integer():
        kind = "integer"
    else:
        kind = "decimal"

    if kind in ("binary", "integer", "constant"):
        default = int(round(default))
        lo, hi = int(lo), int(hi)
    return FeatureSpec(name, kind, default, lo, hi)


def _categorical_spec(name: str, options, defaults: dict) -> FeatureSpec:
    options = [str(o) for o in (options or [])] or [config.MISSING_LABEL]
    default = defaults.get(name)
    if default not in options:
        default = options[0]
    return FeatureSpec(name, "categorical", default, options=options)


def build_specs(metadata: dict, feature_order: list[str]) -> dict[str, FeatureSpec]:
    """Create a FeatureSpec for each model feature, in model order."""
    numeric = metadata.get("numeric_features", {})
    categorical = metadata.get("categorical_features", {})
    defaults = metadata.get("categorical_defaults", {})

    missing = [f for f in feature_order if f not in numeric and f not in categorical]
    if missing:
        raise ArtifactError(
            "Feature metadata is incomplete. These model features have no schema: "
            + ", ".join(missing)
        )

    specs: dict[str, FeatureSpec] = {}
    for feature in feature_order:
        if feature in numeric:
            specs[feature] = _numeric_spec(feature, numeric[feature])
        else:
            specs[feature] = _categorical_spec(feature, categorical[feature], defaults)
    return specs