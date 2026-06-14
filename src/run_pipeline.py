"""Run the full end-to-end bike demand forecasting pipeline."""

from __future__ import annotations

import argparse
import time

from src.analytics import run_analytics
from src.eda import run_eda
from src.evaluate import evaluate
from src.interpret import run_interpretation
from src.load_data import load_processed, save_processed
from src.train import save_artifacts, train_and_select


def run_all(retrain: bool = False) -> None:
    start = time.perf_counter()
    print("=" * 60)
    print("BIKE DEMAND FORECASTING — END-TO-END PIPELINE")
    print("=" * 60)

    print("\n[1/6] Data ingestion & processing")
    df = load_processed()
    save_processed(df)

    print("\n[2/6] Exploratory data analysis")
    eda_report = run_eda(df)

    print("\n[3/6] SQL analytics")
    sql_report = run_analytics(df)

    print("\n[4/6] Model training (chronological split)")
    model, name, meta = train_and_select(df)
    save_artifacts(model, name, meta)

    print("\n[5/6] Evaluation")
    eval_report = evaluate()

    print("\n[6/6] Interpretation")
    interpret_report = run_interpretation()

    elapsed = time.perf_counter() - start
    print("\n" + "=" * 60)
    print(f"Pipeline complete in {elapsed:.1f}s")
    print(f"  Days:           {eda_report['summary']['n_days']}")
    print(f"  Split:          chronological ({meta['split_method']})")
    print(f"  Best model:     {meta['best_model']}")
    print(f"  Test RMSE:      {meta['best_rmse']:.1f}")
    print(f"  Test MAPE:      {meta['best_mape_pct']:.1f}%")
    print(f"  Test R²:        {meta['best_r2']:.3f}")
    print(f"  Top driver:     {interpret_report['top_features'][0]['feature']}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full forecasting pipeline")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    run_all(retrain=args.retrain)


if __name__ == "__main__":
    main()
