"""Interpret regression model — feature importance for demand drivers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, MODELS_DIR, rel_path
from src.load_data import load_processed
from src.train import FEATURE_COLS


def feature_importance_table(model) -> pd.DataFrame:
    reg = model.named_steps["reg"]
    names = list(model.named_steps["preprocess"].get_feature_names_out())

    if hasattr(reg, "feature_importances_"):
        values = reg.feature_importances_
        kind = "importance"
    elif hasattr(reg, "coef_"):
        values = np.abs(reg.coef_)
        kind = "abs_coefficient"
    else:
        raise ValueError("Regressor has no feature_importances_ or coef_")

    return pd.DataFrame({kind: values, "feature": names}).sort_values(kind, ascending=False)


def plot_feature_importance(model, out_dir: Path, top_n: int = 12) -> Path:
    table = feature_importance_table(model).head(top_n)
    col = [c for c in table.columns if c != "feature"][0]
    plot_data = table.sort_values(col, ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_data["feature"], plot_data[col], color="#4C78A8")
    ax.set_title("Top demand drivers — regression model")
    ax.set_xlabel(col.replace("_", " ").title())
    fig.tight_layout()
    path = out_dir / "feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_interpretation(model_path: Path | None = None, out_dir: Path | None = None) -> dict:
    model_path = model_path or (MODELS_DIR / "best_model.joblib")
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}. Run: python -m src.train")

    model = joblib.load(model_path)
    importance_df = feature_importance_table(model)

    figures = {
        "feature_importance": rel_path(plot_feature_importance(model, out_dir)),
    }

    report = {
        "top_features": importance_df.head(12).to_dict(orient="records"),
        "figures": figures,
    }
    out_path = MODELS_DIR / "interpretation_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Interpretation saved: {out_path}")
    return report


def main() -> None:
    run_interpretation()


if __name__ == "__main__":
    main()
