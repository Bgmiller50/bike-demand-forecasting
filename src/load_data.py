"""Download and load the UCI Bike Sharing daily dataset."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    DATA_PROCESSED,
    DATA_RAW,
    DROP_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    PROCESSED_FILENAME,
    RAW_CSV_FILENAME,
    RAW_ZIP_FILENAME,
    TARGET,
    UCI_ZIP_URL,
)


def download_raw(dest_dir: Path | None = None) -> Path:
    dest_dir = dest_dir or DATA_RAW
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / RAW_CSV_FILENAME
    zip_path = dest_dir / RAW_ZIP_FILENAME

    if csv_path.exists():
        print(f"Raw CSV already exists: {csv_path}")
        return csv_path

    if not zip_path.exists():
        print(f"Downloading from {UCI_ZIP_URL} ...")
        response = requests.get(UCI_ZIP_URL, timeout=120)
        response.raise_for_status()
        zip_path.write_bytes(response.content)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(RAW_CSV_FILENAME, path=dest_dir)
    print(f"Extracted {csv_path}")
    return csv_path


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["dteday"])
    df["demand"] = df["cnt"].astype(int)
    df = df.sort_values("date").reset_index(drop=True)

    drop = DROP_COLUMNS + [c for c in LEAKAGE_COLUMNS if c != TARGET]
    df = df.drop(columns=[c for c in drop if c in df.columns])

    keep = ["date"] + NUMERIC_FEATURES + [TARGET]
    return df[keep]


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_RAW / RAW_CSV_FILENAME)
    if not path.exists():
        download_raw(path.parent)
    df = pd.read_csv(path)
    return clean_raw(df)


def save_processed(df: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or (DATA_PROCESSED / PROCESSED_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Processed data saved: {path} ({len(df):,} days)")
    return path


def load_processed(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_PROCESSED / PROCESSED_FILENAME)
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    df = load_raw()
    save_processed(df, path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download bike sharing data")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    raw_path = download_raw()
    if args.download_only:
        return

    df = load_raw(raw_path)
    save_processed(df)
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Mean daily demand: {df[TARGET].mean():.0f} bikes")


if __name__ == "__main__":
    main()
