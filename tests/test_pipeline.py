"""Smoke tests for bike demand forecasting pipeline."""

from pathlib import Path

import pandas as pd
import pytest

from src.analytics import run_analytics
from src.config import PROJECT_ROOT, TARGET
from src.eda import data_quality_summary, run_eda
from src.load_data import load_processed
from src.train import FEATURE_COLS, temporal_split, train_and_select


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_processed()


def test_processed_data_loads(df: pd.DataFrame) -> None:
    assert len(df) > 700
    assert TARGET in df.columns
    assert "date" in df.columns
    assert set(FEATURE_COLS).issubset(df.columns)


def test_no_leakage_columns(df: pd.DataFrame) -> None:
    assert "casual" not in df.columns
    assert "registered" not in df.columns
    assert "cnt" not in df.columns


def test_temporal_split(df: pd.DataFrame) -> None:
    train, test = temporal_split(df)
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(df)


def test_eda_summary(df: pd.DataFrame) -> None:
    summary = data_quality_summary(df)
    assert summary["n_days"] > 700
    assert summary["mean_demand"] > 1000


def test_sql_analytics(df: pd.DataFrame) -> None:
    report = run_analytics(df)
    assert len(report["queries"]) == 3


def test_train_and_select(df: pd.DataFrame) -> None:
    model, name, meta = train_and_select(df)
    assert name in ("ridge", "random_forest", "gradient_boosting")
    assert meta["best_r2"] > 0.5
    assert meta["split_method"] == "chronological"
    preds = model.predict(df[FEATURE_COLS].head(5))
    assert len(preds) == 5


def test_eda_generates_figures(df: pd.DataFrame, tmp_path: Path) -> None:
    out = tmp_path / "figures"
    report = run_eda(df, out_dir=out)
    assert (out / "demand_over_time.png").exists()
    assert len(report["figures"]) >= 5


def test_project_structure() -> None:
    required = [
        PROJECT_ROOT / "src" / "train.py",
        PROJECT_ROOT / "sql" / "01_demand_by_season.sql",
        PROJECT_ROOT / "notebooks" / "01_end_to_end_analysis.ipynb",
        PROJECT_ROOT / "reports" / "PROJECT_REPORT.md",
    ]
    for path in required:
        assert path.exists(), f"Missing: {path}"
