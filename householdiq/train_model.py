"""Train the income model and export everything the Streamlit app needs.

Run from the project root:  python train_model.py
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATA_PATH = BASE_DIR / "Family-Income-and-Expenditure.csv"
TARGET = "Total Household Income"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MISSING = "Not reported / not applicable"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place the FIES CSV in the project root."
        )
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    return df.drop_duplicates().copy()


def identify_features(df):
    # Expenditure columns leak the target — exclude them.
    drop = {c for c in df.columns if "Expenditure" in c} | {TARGET}
    features = [c for c in df.columns if c not in drop]

    numeric, categorical, defaults = {}, {}, {}

    for col in features:
        if df[col].dtype == "object":
            series = df[col].fillna(MISSING).astype(str)
            df[col] = series
            options = sorted(series.unique().tolist())
            categorical[col] = options
            defaults[col] = series.mode().iloc[0] if not series.mode().empty else options[0]
        else:
            series = pd.to_numeric(df[col], errors="coerce")
            median = float(series.median()) if not pd.isna(series.median()) else 0.0
            series = series.fillna(median)
            df[col] = series
            lo, hi = float(series.min()), float(series.max())
            if hi <= lo:
                hi = lo + 1.0
            numeric[col] = {"min": lo, "max": hi, "median": median}

    return df, features, numeric, categorical, defaults


def build_preprocessor(num_cols, cat_cols):
    num_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_tf, num_cols),
        ("cat", cat_tf, cat_cols),
    ])


def build_estimators():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=15, n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)

    print("[1/5] Loading dataset …")
    df = load_data()
    df, features, numeric, categorical, defaults = identify_features(df)
    num_cols = list(numeric)
    cat_cols = list(categorical)
    print(f"      Rows: {len(df):,} | numeric: {len(num_cols)} | categorical: {len(cat_cols)}")

    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)
    estimators = build_estimators()
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    comparison_cv, comparison_test, trained, cv_r2 = [], [], {}, {}

    print("[2/5] Training and cross-validating …")
    for name, estimator in estimators.items():
        print(f"      → {name}")
        pipeline = Pipeline([
            ("prep", preprocessor),
            ("model", estimator),
        ])
        wrapped = TransformedTargetRegressor(
            regressor=pipeline, func=np.log1p, inverse_func=np.expm1,
        )

        cv_res = cross_validate(
            wrapped, X_train, y_train, cv=cv,
            scoring={"r2": "r2",
                     "mae": "neg_mean_absolute_error",
                     "rmse": "neg_root_mean_squared_error"},
            n_jobs=-1,
        )
        cv_r2[name] = float(np.mean(cv_res["test_r2"]))
        comparison_cv.append({
            "Model": name,
            "CV R²": round(cv_r2[name], 4),
            "CV MAE (PHP)": round(float(-np.mean(cv_res["test_mae"])), 2),
            "CV RMSE (PHP)": round(float(-np.mean(cv_res["test_rmse"])), 2),
        })

        wrapped.fit(X_train, y_train)
        y_pred = wrapped.predict(X_test)
        comparison_test.append({
            "Model": name,
            "Test R²": round(float(r2_score(y_test, y_pred)), 4),
            "Test MAE (PHP)": round(float(mean_absolute_error(y_test, y_pred)), 2),
            "Test RMSE (PHP)": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
        })
        trained[name] = wrapped

    best_name = max(cv_r2, key=cv_r2.get)
    best = trained[best_name]
    print(f"[3/5] Selected model: {best_name} (CV R² = {cv_r2[best_name]:.4f})")

    y_pred_best = best.predict(X_test)
    test_metrics = {
        "R²": float(r2_score(y_test, y_pred_best)),
        "MAE (PHP)": float(mean_absolute_error(y_test, y_pred_best)),
        "RMSE (PHP)": float(np.sqrt(mean_squared_error(y_test, y_pred_best))),
    }

    mask = (y_test.values > 0) & (y_pred_best > 0)
    if mask.any():
        ratios = y_test.values[mask] / y_pred_best[mask]
        low_mult = float(np.percentile(ratios, 10))
        high_mult = float(np.percentile(ratios, 90))
    else:
        low_mult, high_mult = 0.63, 1.58
    print(f"      80% interval multipliers: [{low_mult:.3f}, {high_mult:.3f}]")

    print("[4/5] Permutation importance …")
    sample = X_test.sample(n=min(1000, len(X_test)), random_state=RANDOM_STATE)
    perm = permutation_importance(
        best, sample, y_test.loc[sample.index],
        n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1, scoring="r2",
    )
    importance = {
        col: float(max(0.0, val))
        for col, val in zip(features, perm.importances_mean)
    }

    print("[5/5] Writing artifacts …")
    metadata = {
        "numeric_features": numeric,
        "categorical_features": categorical,
        "categorical_defaults": defaults,
        "test_metrics": test_metrics,
        "n_households": int(len(df)),
        "best_model": best_name,
        "interval_80_multiplier": [low_mult, high_mult],
        "feature_importance": importance,
        "sklearn_version": sklearn.__version__,
    }
    (ARTIFACT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    joblib.dump(best, ARTIFACT_DIR / "income_model.joblib")
    pd.DataFrame(comparison_test).to_csv(
        ARTIFACT_DIR / "model_comparison_test.csv", index=False
    )
    pd.DataFrame(comparison_cv).to_csv(
        ARTIFACT_DIR / "model_comparison_cv.csv", index=False
    )

    region_summary = (
        df.groupby("Region")[TARGET].describe()
        if "Region" in df.columns else pd.DataFrame()
    )
    region_summary.to_csv(ARTIFACT_DIR / "region_income_summary.csv")

    print(f"\n✓ Done. Artifacts written to {ARTIFACT_DIR}/")


if __name__ == "__main__":
    main()