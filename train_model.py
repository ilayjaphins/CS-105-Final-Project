"""Train the household-income model and export everything the HouseholdIQ app needs.

This script reproduces the notebook pipeline (Family_Income_Prediction.ipynb):

  1. load + clean the FIES data, drop leakage columns
  2. compare 4 algorithms with 5-fold cross-validation
  3. tune the 3 non-linear models with randomized search
  4. choose the final model by CROSS-VALIDATED log-income R² (training data only)
  5. report metrics once on a held-out test set
  6. refit the chosen configuration on all data and save artifacts/

Usage (project root):
    python train_model.py                      # full run
    python train_model.py --fast               # ~1-2 min smoke test on a subsample
    python train_model.py --data path/to.csv --n-iter 20
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
TARGET = "Total Household Income"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MISSING = "Not reported / not applicable"   # must equal householdiq.config.MISSING_LABEL

# Columns that are consequences/components of income, or impractical for a web form.
LEAKAGE_EXACT = {
    "Imputed House Rental Value",
    "Crop Farming and Gardening expenses",
    "Total Income from Entrepreneurial Acitivites",
}
OTHER_DROP = {
    "Main Source of Income",                    # describes the income itself
    "Household Head Occupation",                # ~280 levels, impractical for a form
    "Household Head Job or Business Indicator", # overlaps with employment information
}


# ------------------------------------------------------------------ metrics
def log_r2(estimator, X, y):
    """R² on the log-income scale (the model-selection rule)."""
    return r2_score(np.log1p(y), np.log1p(np.clip(estimator.predict(X), 0, None)))


# --------------------------------------------------------------------- data
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Pass --data or place the CSV in the project root.")
    df = pd.read_csv(path)
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates()
    return df[df[TARGET] > 0].reset_index(drop=True)


def select_features(df: pd.DataFrame):
    drop = {c for c in df.columns if "Expenditure" in c} | LEAKAGE_EXACT | OTHER_DROP | {TARGET}
    features = [c for c in df.columns if c not in drop]

    # Coded 0/1/2 -> a category, not a quantity
    if "Agricultural Household indicator" in features:
        df["Agricultural Household indicator"] = "Code " + df["Agricultural Household indicator"].astype(str)

    cat_cols = df[features].select_dtypes(exclude="number").columns.tolist()
    num_cols = [c for c in features if c not in cat_cols]
    # Blank categories carry meaning (e.g. head has no job): keep them as their own level
    df[cat_cols] = df[cat_cols].fillna(MISSING).astype(str)
    return df, features, num_cols, cat_cols


# ------------------------------------------------------------------- models
def make_preprocessor(num_cols, cat_cols, scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value=MISSING)),
            ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False)),
        ]), cat_cols),
    ])


def make_model(estimator, num_cols, cat_cols, scale=False):
    # Step names "prep" / "model" are required by householdiq/explain.py (SHAP).
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", make_preprocessor(num_cols, cat_cols, scale)), ("model", estimator)]),
        func=np.log1p, inverse_func=np.expm1,
    )


def search_spaces(fast: bool):
    p = "regressor__model__"
    rf_trees, gb_trees = ([40], [60]) if fast else ([150, 250], [200, 300, 400])
    return {
        "Decision Tree": (DecisionTreeRegressor(random_state=RANDOM_STATE), {
            p + "max_depth": [4, 6, 8, 10, 12, None], p + "min_samples_leaf": [5, 10, 20, 50],
            p + "min_samples_split": [2, 10, 30]}),
        "Random Forest": (RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE), {
            p + "n_estimators": rf_trees, p + "max_depth": [12, 20, None],
            p + "min_samples_leaf": [2, 5, 10], p + "max_features": ["sqrt", 0.3, 0.5]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=RANDOM_STATE), {
            p + "n_estimators": gb_trees, p + "learning_rate": [0.03, 0.05, 0.1],
            p + "max_depth": [3, 4, 5], p + "subsample": [0.7, 0.85, 1.0],
            p + "min_samples_leaf": [5, 20]}),
    }


def evaluate(model, X_test, y_test):
    pred = np.clip(model.predict(X_test), 0, None)
    return {
        "R²": r2_score(y_test, pred),
        "R² (log)": r2_score(np.log1p(y_test), np.log1p(pred)),
        "MAE (PHP)": mean_absolute_error(y_test, pred),
        "RMSE (PHP)": float(np.sqrt(mean_squared_error(y_test, pred))),
        "Median AE (PHP)": float(np.median(np.abs(y_test - pred))),
        "MAPE (%)": float(np.mean(np.abs(y_test - pred) / y_test) * 100),
    }


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=BASE_DIR / "Family-Income-and-Expenditure.csv")
    ap.add_argument("--out", type=Path, default=BASE_DIR / "artifacts")
    ap.add_argument("--n-iter", type=int, default=8, help="randomized-search configurations per model")
    ap.add_argument("--fast", action="store_true", help="quick smoke test on a 6,000-row subsample")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and cleaning data ...")
    df = load_data(args.data)
    if args.fast:
        df = df.sample(6000, random_state=RANDOM_STATE).reset_index(drop=True)
        args.n_iter = min(args.n_iter, 2)
    df, features, num_cols, cat_cols = select_features(df)
    print(f"      {len(df):,} households | {len(num_cols)} numeric + {len(cat_cols)} categorical features")

    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    print("[2/6] Baseline comparison (5-fold CV) ...")
    cv = KFold(5 if not args.fast else 3, shuffle=True, random_state=RANDOM_STATE)
    baselines = {
        "Linear Regression": make_model(LinearRegression(), num_cols, cat_cols, scale=True),
        "Decision Tree": make_model(DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE), num_cols, cat_cols),
        "Random Forest": make_model(RandomForestRegressor(n_estimators=40 if args.fast else 150, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE), num_cols, cat_cols),
        "Gradient Boosting": make_model(GradientBoostingRegressor(n_estimators=60 if args.fast else 200, max_depth=3, random_state=RANDOM_STATE), num_cols, cat_cols),
    }
    scoring = {"r2": "r2", "log_r2": log_r2, "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
    cv_rows = []
    for name, m in baselines.items():
        r = cross_validate(m, X_train, y_train, cv=cv, scoring=scoring)
        cv_rows.append({"Model": name, "CV R²": r["test_r2"].mean(), "CV MAE (PHP)": -r["test_mae"].mean(),
                        "CV RMSE (PHP)": -r["test_rmse"].mean(), "CV R² (log)": r["test_log_r2"].mean()})
        print(f"      {name}: CV R² {cv_rows[-1]['CV R²']:.3f} | log {cv_rows[-1]['CV R² (log)']:.3f}")
    print(f"[3/6] Hyperparameter tuning (randomized search, n_iter={args.n_iter}) ...")
    tuned = {"Linear Regression": baselines["Linear Regression"].fit(X_train, y_train)}
    tune_rows = []
    for name, (est, grid) in search_spaces(args.fast).items():
        rs = RandomizedSearchCV(make_model(est, num_cols, cat_cols), grid, n_iter=args.n_iter, cv=2 if args.fast else 3,
                                scoring=log_r2, random_state=RANDOM_STATE, n_jobs=-1 if name == "Decision Tree" else 1)
        rs.fit(X_train, y_train)
        tuned[name] = rs.best_estimator_
        params = {k.split("__")[-1]: v for k, v in rs.best_params_.items()}
        tune_rows.append({"Model": name, "Best CV R² (log)": rs.best_score_, "Best parameters": json.dumps(params, default=str)})
        print(f"      {name}: best CV log-R² {rs.best_score_:.3f}")

    # Re-score all four FINAL candidates with the same 5-fold CV on the training data.
    # Selection uses only this; the test set is touched once, below.
    print("      Cross-validating the tuned models (same folds for all four) ...")
    cv_rows, cv_score = [], {}
    for name, m in tuned.items():
        r = cross_validate(m, X_train, y_train, cv=cv, scoring=scoring)
        cv_score[name] = float(r["test_log_r2"].mean())
        cv_rows.append({"Model": name, "CV R²": r["test_r2"].mean(), "CV MAE (PHP)": -r["test_mae"].mean(),
                        "CV RMSE (PHP)": -r["test_rmse"].mean(), "CV R² (log)": cv_score[name]})
    cv_df = pd.DataFrame(cv_rows)
    best_name = max(cv_score, key=cv_score.get)
    print(f"[4/6] Selected model: {best_name} (CV log-R² = {cv_score[best_name]:.4f})")

    print("[5/6] Held-out test evaluation + interpretation ...")
    test_metrics_all = {n: evaluate(m, X_test, y_test) for n, m in tuned.items()}
    test_df = pd.DataFrame([{"Model": n, "Test R²": m["R²"], "Test MAE (PHP)": m["MAE (PHP)"], "Test RMSE (PHP)": m["RMSE (PHP)"],
                             "Test R² (log)": m["R² (log)"], "Test Median AE (PHP)": m["Median AE (PHP)"],
                             "Test MAPE (%)": m["MAPE (%)"]} for n, m in test_metrics_all.items()])
    best = tuned[best_name]
    pred = np.clip(best.predict(X_test), 0, None)

    ratio = y_test.values / np.clip(pred, 1, None)
    low_mult, high_mult = float(np.percentile(ratio, 10)), float(np.percentile(ratio, 90))
    print(f"      80% interval multipliers: x{low_mult:.3f} to x{high_mult:.3f}")

    grp = pd.DataFrame({"actual": y_test.values, "pred": pred})
    grp["Income group"] = pd.qcut(grp["actual"], 5, labels=["Lowest 20%", "Low", "Middle", "High", "Highest 20%"])
    grp["abs_pct_err"] = np.abs(grp.actual - grp.pred) / grp.actual * 100
    grp["bias_pct"] = (grp.pred - grp.actual) / grp.actual * 100
    err_by_group = grp.groupby("Income group", observed=True).agg(
        median_abs_pct_error=("abs_pct_err", "median"), median_bias_pct=("bias_pct", "median"))

    sample = X_test.sample(n=min(3000, len(X_test)), random_state=RANDOM_STATE)
    perm = permutation_importance(best, sample, y_test.loc[sample.index], n_repeats=5, random_state=RANDOM_STATE,
                                  n_jobs=1, scoring=log_r2)
    importance = {c: float(max(0.0, v)) for c, v in zip(features, perm.importances_mean)}

    print("[6/6] Refitting on all data and writing artifacts ...")
    final_model = clone(best).fit(X, y)   # same configuration, all households

    numeric = {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())} for c in num_cols}
    categorical = {c: sorted(X[c].unique().tolist()) for c in cat_cols}
    defaults = {c: str(X[c].mode().iloc[0]) for c in cat_cols}
    metadata = {
        "numeric_features": numeric, "categorical_features": categorical, "categorical_defaults": defaults,
        "test_metrics": {k: float(v) for k, v in test_metrics_all[best_name].items()},
        "n_households": int(len(df)), "best_model": best_name,
        "interval_80_multiplier": [low_mult, high_mult],
        "feature_importance": importance, "sklearn_version": sklearn.__version__,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump(final_model, out / "income_model.joblib", compress=3)
    test_df.round(4).to_csv(out / "model_comparison_test.csv", index=False)
    cv_df.round(4).to_csv(out / "model_comparison_cv.csv", index=False)
    pd.DataFrame(tune_rows).to_csv(out / "tuning_results.csv", index=False)
    err_by_group.round(2).to_csv(out / "error_by_income_group.csv")
    pd.DataFrame({"Actual": y_test.values, "Predicted": pred.round(0)}).to_csv(out / "test_predictions.csv", index=False)
    df.groupby("Region")[TARGET].describe().to_csv(out / "region_income_summary.csv")

    print(f"\nDone. Best model: {best_name}")
    print(test_df.set_index("Model").round(3).to_string())
    print(f"Artifacts written to {out}/")


if __name__ == "__main__":
    main()
