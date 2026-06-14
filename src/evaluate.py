"""Evaluate regression forecasts — RMSE, residuals, actual vs predicted."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, MODELS_DIR, TARGET, rel_path
from src.load_data import load_processed
from src.train import FEATURE_COLS, regression_metrics, temporal_split


def evaluate(model_path: Path | None = None) -> dict:
    model_path = model_path or (MODELS_DIR / "best_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}. Run: python -m src.train")

    df = load_processed()
    train_df, test_df = temporal_split(df)

    model = joblib.load(model_path)
    y_test = test_df[TARGET].values
    y_pred = model.predict(test_df[FEATURE_COLS])
    metrics = regression_metrics(y_test, y_pred)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Actual vs predicted over test period
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(test_df["date"], y_test, label="Actual", color="#4C78A8", linewidth=1.5)
    ax.plot(test_df["date"], y_pred, label="Predicted", color="#E45756", linewidth=1.5, alpha=0.8)
    ax.set_title("Actual vs predicted demand (test period)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily rentals")
    ax.legend()
    fig.tight_layout()
    ts_path = FIGURES_DIR / "actual_vs_predicted.png"
    fig.savefig(ts_path, dpi=150)
    plt.close(fig)

    # Residuals
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.6, color="#4C78A8")
    axes[0].axhline(0, color="gray", linestyle="--")
    axes[0].set_xlabel("Predicted demand")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residual plot")

    axes[1].hist(residuals, bins=20, color="#E45756", edgecolor="white")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual distribution")
    fig.tight_layout()
    res_path = FIGURES_DIR / "residuals.png"
    fig.savefig(res_path, dpi=150)
    plt.close(fig)

    # Predicted vs actual scatter
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, y_pred, alpha=0.6, color="#4C78A8")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, linestyle="--", color="gray")
    ax.set_xlabel("Actual demand")
    ax.set_ylabel("Predicted demand")
    ax.set_title(f"Predicted vs actual (R²={metrics['r2']:.3f})")
    fig.tight_layout()
    scatter_path = FIGURES_DIR / "predicted_vs_actual.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)

    print("Regression metrics (test set):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    report = {
        "metrics": metrics,
        "figures": {
            "actual_vs_predicted": rel_path(ts_path),
            "residuals": rel_path(res_path),
            "predicted_vs_actual": rel_path(scatter_path),
        },
    }
    out = MODELS_DIR / "evaluation_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"Report saved: {out}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()
    evaluate(args.model)


if __name__ == "__main__":
    main()
