"""Train demand forecasting regressors with chronological train/test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, NUMERIC_FEATURES, RANDOM_STATE, TARGET, TEST_SIZE
from src.load_data import load_processed

FEATURE_COLS = NUMERIC_FEATURES


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split — no future leakage into training."""
    split_idx = int(len(df) * (1 - TEST_SIZE))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mask = y_true >= 50
    mape = (
        float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        if mask.sum()
        else 0.0
    )
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "mape_pct": mape, "r2": r2}


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                FEATURE_COLS,
            )
        ]
    )


def make_models() -> dict[str, Pipeline]:
    preprocessor = build_preprocessor()
    return {
        "ridge": Pipeline(
            steps=[("preprocess", preprocessor), ("reg", Ridge(alpha=1.0, random_state=RANDOM_STATE))]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def train_and_select(df: pd.DataFrame) -> tuple[Pipeline, str, dict]:
    train_df, test_df = temporal_split(df)
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET].values
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET].values

    tscv = TimeSeriesSplit(n_splits=5)
    results: dict[str, dict] = {}
    best_name = ""
    best_rmse = float("inf")
    best_model: Pipeline | None = None

    for name, pipeline in make_models().items():
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = regression_metrics(y_test, y_pred)
        results[name] = {
            **metrics,
            "cv_rmse_mean": float(-cv_scores.mean()),
            "cv_rmse_std": float(cv_scores.std()),
        }
        print(
            f"{name}: test RMSE = {metrics['rmse']:.1f} | "
            f"MAPE = {metrics['mape_pct']:.1f}% | R² = {metrics['r2']:.3f}"
        )
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_name = name
            best_model = pipeline

    assert best_model is not None
    best_metrics = results[best_name]
    meta = {
        "best_model": best_name,
        "best_rmse": best_metrics["rmse"],
        "best_mae": best_metrics["mae"],
        "best_mape_pct": best_metrics["mape_pct"],
        "best_r2": best_metrics["r2"],
        "cv_rmse_mean": best_metrics["cv_rmse_mean"],
        "model_comparison": results,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_end_date": str(train_df["date"].max().date()),
        "test_start_date": str(test_df["date"].min().date()),
        "split_method": "chronological",
        "feature_columns": FEATURE_COLS,
    }
    return best_model, best_name, meta


def save_artifacts(
    model: Pipeline, model_name: str, meta: dict, out_dir: Path | None = None
) -> None:
    out_dir = out_dir or MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "best_model.joblib")
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model ({model_name}) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    model_path = MODELS_DIR / "best_model.joblib"
    if model_path.exists() and not args.retrain:
        print(f"Model exists at {model_path}. Use --retrain to overwrite.")
        return

    df = load_processed()
    model, name, meta = train_and_select(df)
    save_artifacts(model, name, meta)


if __name__ == "__main__":
    main()
