# Daily Bike Demand Forecasting

[![CI](https://github.com/Bgmiller50/bike-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Bgmiller50/bike-demand-forecasting/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Regression](https://img.shields.io/badge/Task-Regression-green)](#results)
[![Time Series](https://img.shields.io/badge/Validation-Chronological-orange)](#pipeline)

> **Regression + time series** pipeline forecasting daily bike rentals — rounds out a classification-heavy portfolio with chronological validation and forecasting metrics.

**Author:** [Barrington Miller](https://github.com/Bgmiller50) — M.S. Data Science

---

## What makes this well-rounded

| Dimension | This project | Other portfolio repos |
|-----------|--------------|-----------------------|
| Problem type | **Regression / forecasting** | Classification |
| Validation | **Chronological split** | Random stratified |
| Metrics | **RMSE, MAPE, R²** | ROC-AUC, sensitivity |
| Leakage control | Drops component targets | Clinical thresholds |
| Domain | Mobility / operations | Healthcare + product |

Other portfolio repos: [heart-disease-ml](https://github.com/Bgmiller50/heart-disease-ml) · [hospital-readmission-ml](https://github.com/Bgmiller50/hospital-readmission-ml) · [customer-churn-ml](https://github.com/Bgmiller50/customer-churn-ml)

---

## Results

| Metric | Value |
|--------|-------|
| Days of data | **731** |
| Best model | Gradient Boosting |
| Test R² | **0.717** |
| Test RMSE | **996** rentals/day |
| Test MAPE | **20.8%** |
| Validation | Chronological (no future leakage) |

<p align="center">
  <img src="reports/figures/actual_vs_predicted.png" width="48%" alt="Actual vs predicted" />
  <img src="reports/figures/demand_over_time.png" width="48%" alt="Demand over time" />
</p>

<p align="center">
  <img src="reports/figures/feature_importance.png" width="48%" alt="Feature importance" />
  <img src="reports/figures/residuals.png" width="48%" alt="Residuals" />
</p>

📄 [reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md) · 📓 [notebooks/01_end_to_end_analysis.ipynb](notebooks/01_end_to_end_analysis.ipynb)

---

## Quick start

```bash
git clone https://github.com/Bgmiller50/bike-demand-forecasting.git
cd bike-demand-forecasting
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make pipeline   # downloads the UCI dataset on first run
make test       # pytest smoke tests
```

Tests also run on every push and pull request via [GitHub Actions](.github/workflows/ci.yml) (Python 3.11).

---

## Pipeline

| Stage | Module | Output |
|-------|--------|--------|
| 1. Ingestion | `src/load_data.py` | 731 cleaned daily records |
| 2. EDA | `src/eda.py` | Seasonality + weather figures |
| 3. SQL | `src/analytics.py` | Segment demand patterns |
| 4. Train | `src/train.py` | Ridge / RF / GBM with TimeSeriesSplit |
| 5. Evaluate | `src/evaluate.py` | RMSE, residuals, actual vs predicted |
| 6. Interpret | `src/interpret.py` | Feature importance |

---

## Full portfolio (4 projects)

| Repo | Type | Highlights |
|------|------|------------|
| [heart-disease-ml](https://github.com/Bgmiller50/heart-disease-ml) | Clinical classification | ROC-AUC 0.96 |
| [hospital-readmission-ml](https://github.com/Bgmiller50/hospital-readmission-ml) | Healthcare ops @ scale | 101K rows + SQL |
| [customer-churn-ml](https://github.com/Bgmiller50/customer-churn-ml) | Product analytics | SHAP + retention |
| **bike-demand-forecasting** | **Regression / time series** | **Chronological validation** |

---

## License

Released under the [MIT License](LICENSE). Data: [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0).

---

## Contact

**Barrington Miller** — Austin, TX · barringtonmiller55@gmail.com · [GitHub](https://github.com/Bgmiller50)
