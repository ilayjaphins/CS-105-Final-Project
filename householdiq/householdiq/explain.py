"""Per-prediction explanations (SHAP with a what-if fallback)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COLUMNS = ["Feature", "Your answer", "Effect (%)", "Direction"]
RAISES = "Raises estimate"
LOWERS = "Lowers estimate"


class Explainer:
    def __init__(self, model, feature_order, specs):
        self.model = model
        self.feature_order = list(feature_order)
        self.specs = specs
        self.method = "what-if"
        self._prep = None
        self._tree = None
        self._names: list[str] = []
        self._cat_cols = sorted(
            (n for n, s in specs.items() if s.kind == "categorical"), key=len, reverse=True
        )
        self._init_shap()

    def _init_shap(self) -> None:
        try:
            import shap

            inner = getattr(self.model, "regressor_", self.model)
            steps = getattr(inner, "named_steps", {})
            prep, estimator = steps.get("prep"), steps.get("model")
            if prep is None or estimator is None:
                return
            self._tree = shap.TreeExplainer(estimator)
            self._prep = prep
            self._names = list(prep.get_feature_names_out())
            self.method = "SHAP"
        except Exception:  # noqa: BLE001
            logger.info("SHAP unavailable, using what-if explanations.", exc_info=True)
            self._tree = None

    def explain(self, row: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
        effects = None
        if self._tree is not None:
            try:
                effects = self._shap_effects(row)
            except Exception:  # noqa: BLE001
                logger.warning("SHAP explanation failed; using fallback.", exc_info=True)
        if effects is None:
            effects = self._whatif_effects(row)

        table = pd.DataFrame(
            {
                "Feature": effects.index,
                "Your answer": [str(row.iloc[0][f]) for f in effects.index],
                "Effect (%)": (np.expm1(effects.values) * 100).round(1),
            }
        )
        table["Direction"] = np.where(table["Effect (%)"] >= 0, RAISES, LOWERS)
        table = table[table["Effect (%)"].abs() >= 0.1]
        order = table["Effect (%)"].abs().sort_values(ascending=False).index
        return table.loc[order].head(top_n).reset_index(drop=True)[COLUMNS]

    # ----------------------------------------------------------------- helpers
    def _shap_effects(self, row: pd.DataFrame) -> pd.Series:
        x = self._prep.transform(row)
        values = np.asarray(self._tree.shap_values(x))
        if values.ndim == 2:
            values = values[0]
        effects = {}
        for feature in self.feature_order:
            prefix_num = f"num__{feature}"
            prefix_cat = f"cat__{feature}_"
            total = 0.0
            for i, name in enumerate(self._names):
                if name == prefix_num or name.startswith(prefix_cat):
                    total += float(values[i])
            effects[feature] = total
        return pd.Series(effects)

    def _whatif_effects(self, row: pd.DataFrame) -> pd.Series:
        baseline = float(np.asarray(self.model.predict(row))[0])
        baseline_log = float(np.log1p(max(baseline, 0.0)))
        effects = {}
        for feature in self.feature_order:
            spec = self.specs[feature]
            perturbed = row.copy()
            perturbed[feature] = spec.default
            try:
                pred = float(np.asarray(self.model.predict(perturbed))[0])
            except Exception:  # noqa: BLE001
                effects[feature] = 0.0
                continue
            pred = max(pred, 0.0)
            # Effect of your answer vs typical = log(yours) - log(typical)
            effects[feature] = baseline_log - float(np.log1p(pred))
        return pd.Series(effects)