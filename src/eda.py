"""Exploratory analysis — demand trends, seasonality, and weather."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, NUMERIC_FEATURES, SEASON_LABELS, TARGET, WEATHER_LABELS, rel_path
from src.load_data import load_processed


def data_quality_summary(df: pd.DataFrame) -> dict:
    missing = df[NUMERIC_FEATURES + [TARGET]].isna().sum()
    return {
        "n_days": int(len(df)),
        "n_features": len(NUMERIC_FEATURES),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "mean_demand": round(float(df[TARGET].mean()), 1),
        "median_demand": float(df[TARGET].median()),
        "max_demand": int(df[TARGET].max()),
        "missing_counts": {k: int(v) for k, v in missing.items() if v > 0},
    }


def plot_demand_over_time(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["date"], df[TARGET], color="#4C78A8", linewidth=1)
    ax.set_title("Daily bike rental demand over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total rentals")
    fig.tight_layout()
    path = out_dir / "demand_over_time.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_demand_by_season(df: pd.DataFrame, out_dir: Path) -> Path:
    plot_df = df.copy()
    plot_df["season_label"] = plot_df["season"].map(SEASON_LABELS)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(
        data=plot_df, x="season_label", y=TARGET,
        hue="season_label", palette="muted", legend=False, ax=ax,
    )
    ax.set_title("Daily demand by season")
    ax.set_xlabel("")
    fig.tight_layout()
    path = out_dir / "demand_by_season.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_demand_by_weather(df: pd.DataFrame, out_dir: Path) -> Path:
    plot_df = df.copy()
    plot_df["weather_label"] = plot_df["weathersit"].map(WEATHER_LABELS)
    rates = plot_df.groupby("weather_label")[TARGET].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    rates.plot(kind="barh", ax=ax, color="#E45756")
    ax.set_title("Average daily demand by weather")
    ax.set_xlabel("Mean rentals")
    fig.tight_layout()
    path = out_dir / "demand_by_weather.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    corr = df[NUMERIC_FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, square=True)
    ax.set_title("Feature correlation matrix")
    fig.tight_layout()
    path = out_dir / "correlation_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_workingday_pattern(df: pd.DataFrame, out_dir: Path) -> Path:
    plot_df = df.copy()
    plot_df["day_type"] = plot_df["workingday"].map({0: "Weekend/Holiday", 1: "Working day"})
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=plot_df, x="day_type", y=TARGET,
        hue="day_type", palette=["#4C78A8", "#E45756"], legend=False, ax=ax,
    )
    ax.set_title("Demand: working days vs weekends/holidays")
    ax.set_xlabel("")
    fig.tight_layout()
    path = out_dir / "demand_by_workingday.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_eda(df: pd.DataFrame | None = None, out_dir: Path | None = None) -> dict:
    if df is None:
        df = load_processed()
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = data_quality_summary(df)
    figures = {
        "demand_over_time": rel_path(plot_demand_over_time(df, out_dir)),
        "demand_by_season": rel_path(plot_demand_by_season(df, out_dir)),
        "demand_by_weather": rel_path(plot_demand_by_weather(df, out_dir)),
        "correlation_heatmap": rel_path(plot_correlation_heatmap(df, out_dir)),
        "demand_by_workingday": rel_path(plot_workingday_pattern(df, out_dir)),
    }

    report = {"summary": summary, "figures": figures}
    report_path = out_dir.parent / "eda_summary.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"EDA complete — {summary['n_days']} days, mean demand {summary['mean_demand']}")
    return report


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
