"""Input validation for the single-household form and CSV batch uploads."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from . import config
from .schema import FeatureSpec


def consistency_errors(values: dict) -> list[str]:
    """Rules the number inputs cannot enforce on their own."""
    errors = []
    size = values.get(config.COL_FAMILY_SIZE)
    employed = values.get(config.COL_EMPLOYED)
    under_5 = values.get(config.COL_UNDER_5)
    age_5_17 = values.get(config.COL_AGE_5_17)

    if size is not None and employed is not None and employed > size:
        errors.append(
            "Employed family members cannot be more than the total number "
            "of family members."
        )
    if size is not None and under_5 is not None and age_5_17 is not None \
            and under_5 + age_5_17 > size:
        errors.append(
            "Children under 5 plus children aged 5–17 cannot be more than the "
            "total number of family members."
        )
    return errors


@dataclass
class BatchValidation:
    clean: pd.DataFrame | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.clean is not None


def _tidy_columns(columns) -> list[str]:
    return [re.sub(r"\s+", " ", str(c)).strip() for c in columns]


def _rows(index, limit: int = 5) -> str:
    numbers = [str(int(i) + 2) for i in list(index)[:limit]]
    more = "..." if len(index) > limit else ""
    return ", ".join(numbers) + more


def template_frame(specs: dict[str, FeatureSpec]) -> pd.DataFrame:
    """A one-row CSV template filled with default answers."""
    return pd.DataFrame([{name: spec.default for name, spec in specs.items()}])


def validate_batch(raw: pd.DataFrame, specs: dict[str, FeatureSpec]) -> BatchValidation:
    result = BatchValidation()
    feature_order = list(specs)

    if raw.empty:
        result.errors.append("The file has no rows.")
        return result
    if len(raw) > config.MAX_BATCH_ROWS:
        result.errors.append(
            f"The file has {len(raw):,} rows. Please upload at most "
            f"{config.MAX_BATCH_ROWS:,} rows at a time."
        )
        return result

    df = raw.copy()
    df.columns = _tidy_columns(df.columns)

    missing = [f for f in feature_order if f not in df.columns]
    if missing:
        result.errors.append(
            "These required columns are missing: " + ", ".join(missing)
            + ". Download the template to see the expected columns."
        )
        return result

    extra = [c for c in df.columns if c not in specs]
    if extra:
        result.warnings.append(
            "These columns will be ignored: " + ", ".join(extra)
        )

    cleaned = df[feature_order].copy()

    for name, spec in specs.items():
        column = cleaned[name]

        if spec.kind == "categorical":
            allowed = set(spec.options)
            bad_mask = ~column.astype(str).isin(allowed) & column.notna()
            if bad_mask.any():
                shown = ", ".join(sorted(allowed))[:200]
                result.errors.append(
                    f"Column '{name}' has {int(bad_mask.sum())} value(s) that are not "
                    f"among the allowed options: {shown}..."
                )
                return result
            cleaned[name] = column.astype(str).fillna(spec.default)

        else:
            numeric = pd.to_numeric(column, errors="coerce")
            bad_mask = numeric.isna() & column.notna()
            if bad_mask.any():
                result.errors.append(
                    f"Column '{name}' must contain numbers only "
                    f"(problem rows: {_rows(numeric[bad_mask].index)})."
                )
                return result

            numeric = numeric.fillna(spec.default)
            if spec.minimum is not None and (numeric < spec.minimum).any():
                result.errors.append(
                    f"Column '{name}' has values below the minimum ({spec.minimum:,.0f})."
                )
                return result
            if spec.maximum is not None and (numeric > spec.maximum).any():
                result.errors.append(
                    f"Column '{name}' has values above the maximum ({spec.maximum:,.0f})."
                )
                return result
            cleaned[name] = numeric

    # Per-row consistency as warnings (don't block the batch)
    for idx, row in cleaned.iterrows():
        problems = consistency_errors(row.to_dict())
        for p in problems:
            result.warnings.append(f"Row {idx + 2}: {p}")

    result.clean = cleaned.reset_index(drop=True)
    return result